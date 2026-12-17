import dataclasses
import os
from pathlib import Path

import pytest

from repo_ready.source_budget import BudgetReport, analyze_source_budget


def write(root: Path, relpath: str, size: int) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    return root


def test_empty_repository(repo):
    report = analyze_source_budget(repo, limit_bytes=100)
    assert report == BudgetReport(
        total_bytes=0,
        limit_bytes=100,
        headroom_bytes=100,
        overage_bytes=0,
        file_count=0,
        symlink_count=0,
        largest_files=(),
        largest_dirs=(),
        offenders=(),
    )
    assert report.within_budget


def test_default_limit_is_128_mib(repo):
    write(repo, "a.py", 10)
    report = analyze_source_budget(repo)
    assert report.limit_bytes == 134_217_728
    assert report.headroom_bytes == 134_217_718


def test_totals_listings_and_offenders(repo):
    write(repo, "README.md", 5)
    write(repo, "src/app.py", 30)
    write(repo, "src/pkg/util.py", 20)
    write(repo, "data/dump.SQL", 40)
    write(repo, "data/release.tar.gz", 25)
    write(repo, "docs/guide.md", 1)

    report = analyze_source_budget(repo, limit_bytes=100)

    assert report.total_bytes == 121
    assert report.file_count == 6
    assert report.headroom_bytes == 0
    assert report.overage_bytes == 21
    assert not report.within_budget
    assert report.largest_files == (
        ("data/dump.SQL", 40),
        ("src/app.py", 30),
        ("data/release.tar.gz", 25),
        ("src/pkg/util.py", 20),
        ("README.md", 5),
        ("docs/guide.md", 1),
    )
    assert report.largest_dirs == (("data", 65), ("src", 50), ("docs", 1))
    assert report.offenders == (("data/dump.SQL", 40), ("data/release.tar.gz", 25))


@pytest.mark.parametrize(
    ("limit", "headroom", "overage", "within"),
    [(11, 1, 0, True), (10, 0, 0, True), (9, 0, 1, False), (0, 0, 10, False)],
)
def test_limit_boundaries(repo, limit, headroom, overage, within):
    write(repo, "a.bin", 10)
    report = analyze_source_budget(repo, limit_bytes=limit)
    assert (report.headroom_bytes, report.overage_bytes) == (headroom, overage)
    assert report.within_budget is within


def test_top_n_truncates_and_ties_break_by_path(repo):
    for name in ("c", "a", "b"):
        write(repo, f"{name}/f.txt", 7)
    write(repo, "z.txt", 9)

    report = analyze_source_budget(repo, top_n=2)
    assert report.largest_files == (("z.txt", 9), ("a/f.txt", 7))
    assert report.largest_dirs == (("a", 7), ("b", 7))

    empty = analyze_source_budget(repo, top_n=0)
    assert empty.largest_files == ()
    assert empty.largest_dirs == ()
    assert empty.total_bytes == 30


def test_offenders_are_not_truncated_by_top_n(repo):
    for i in range(3):
        write(repo, f"backups/{i}.zip", 1)
    report = analyze_source_budget(repo, top_n=1)
    assert report.offenders == (
        ("backups/0.zip", 1),
        ("backups/1.zip", 1),
        ("backups/2.zip", 1),
    )


def test_empty_top_level_directory_is_listed_with_zero_bytes(repo):
    (repo / "empty").mkdir()
    write(repo, "src/a.py", 3)
    report = analyze_source_budget(repo)
    assert report.largest_dirs == (("src", 3), ("empty", 0))


def test_code_files_are_not_offenders(repo):
    write(repo, "src/zipfile_helper.py", 3)
    write(repo, "src/backup.sql.py", 3)
    write(repo, "gz", 3)
    assert analyze_source_budget(repo).offenders == ()


def test_git_directory_is_skipped(repo):
    write(repo, ".git/objects/pack/big.pack", 1000)
    write(repo, "src/a.py", 2)
    report = analyze_source_budget(repo)
    assert report.total_bytes == 2
    assert report.largest_dirs == (("src", 2),)


def test_symlinks_are_not_followed_or_sized(tmp_path, repo):
    outside = tmp_path / "outside"
    write(outside, "secret.zip", 500)
    write(outside, "nested/huge.bin", 1000)
    write(repo, "src/a.py", 4)
    os.symlink(outside / "secret.zip", repo / "leak.zip")
    os.symlink(outside, repo / "linked_dir")
    os.symlink("src", repo / "src_link")
    os.symlink(repo / "missing", repo / "dangling")

    report = analyze_source_budget(repo)

    assert report.total_bytes == 4
    assert report.file_count == 1
    assert report.symlink_count == 4
    assert report.largest_files == (("src/a.py", 4),)
    assert report.largest_dirs == (("src", 4),)
    assert report.offenders == ()


def test_symlink_loop_does_not_hang(repo):
    write(repo, "a/b.txt", 1)
    os.symlink("..", repo / "a" / "up")
    report = analyze_source_budget(repo)
    assert report.total_bytes == 1
    assert report.symlink_count == 1


def test_non_regular_files_are_ignored(repo):
    write(repo, "a.txt", 2)
    os.mkfifo(repo / "pipe")
    report = analyze_source_budget(repo)
    assert report.file_count == 1
    assert report.total_bytes == 2


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores permissions")
def test_unreadable_directory_is_skipped(repo):
    write(repo, "ok.txt", 3)
    locked = repo / "locked"
    write(repo, "locked/hidden.txt", 50)
    locked.chmod(0)
    try:
        report = analyze_source_budget(repo)
    finally:
        locked.chmod(0o755)
    assert report.total_bytes == 3
    assert report.largest_dirs == (("locked", 0),)


def test_file_contents_are_never_reported(repo):
    (repo / "secrets.env").write_text("API_KEY=hunter2\n", encoding="utf-8")
    report = analyze_source_budget(repo)
    assert "hunter2" not in repr(report)
    assert report.largest_files == (("secrets.env", 16),)


def test_accepts_string_path_and_is_deterministic(repo):
    write(repo, "b/x.tar", 3)
    write(repo, "a/y.py", 3)
    first = analyze_source_budget(repo)
    assert analyze_source_budget(str(repo)) == first
    assert analyze_source_budget(repo) == first


def test_report_is_frozen(repo):
    report = analyze_source_budget(repo)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.total_bytes = 1  # type: ignore[misc]


def test_missing_or_file_root_raises_value_error(tmp_path):
    with pytest.raises(ValueError):
        analyze_source_budget(tmp_path / "missing")
    write(tmp_path, "file.txt", 1)
    with pytest.raises(ValueError):
        analyze_source_budget(tmp_path / "file.txt")


@pytest.mark.parametrize("kwargs", [{"limit_bytes": -1}, {"top_n": -1}])
def test_negative_arguments_raise_value_error(repo, kwargs):
    with pytest.raises(ValueError):
        analyze_source_budget(repo, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"limit_bytes": 1.5}, {"limit_bytes": True}, {"top_n": "3"}, {"top_n": None}],
)
def test_non_int_arguments_raise_type_error(repo, kwargs):
    with pytest.raises(TypeError):
        analyze_source_budget(repo, **kwargs)
