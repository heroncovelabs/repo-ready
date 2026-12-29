from __future__ import annotations

import hashlib
import os
import stat

import pytest

from repo_ready.d29a_digest_index_250 import (
    DigestIndex,
    DigestIndexError,
    FileDigest,
    build_index,
    diff_indexes,
    parse_index,
    render_index,
)

HA = hashlib.sha256(b"alpha").hexdigest()
HB = hashlib.sha256(b"beta").hexdigest()
HC = hashlib.sha256(b"gamma").hexdigest()


def fd(path: str, sha: str = HA, mode: int = 0o644, size: int = 5) -> FileDigest:
    return FileDigest(path, sha, mode, size)


# --- FileDigest validation -------------------------------------------------


def test_file_digest_accepts_valid_record() -> None:
    record = fd("a/b.txt", HA, 0o755, 0)
    assert record.path == "a/b.txt"
    assert record.mode == 0o755


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "./a", "a/../b", "a/.", "a\\b", "a\nb", "a\rb", "a\0b", "."],
)
def test_file_digest_rejects_bad_paths(path: str) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest(path, HA, 0o644, 1)


def test_file_digest_rejects_non_string_path() -> None:
    with pytest.raises(DigestIndexError):
        FileDigest(None, HA, 0o644, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("sha", ["", "ABCDEF" + "0" * 58, "0" * 63, "g" * 64, None])
def test_file_digest_rejects_bad_sha(sha: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest("a", sha, 0o644, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o10000, True, "644", None, 420.0])
def test_file_digest_rejects_bad_mode(mode: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest("a", HA, mode, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [-1, False, "1", 1.5])
def test_file_digest_rejects_bad_size(size: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest("a", HA, 0o644, size)  # type: ignore[arg-type]


def test_file_digest_boundary_mode_and_size() -> None:
    assert FileDigest("a", HA, 0, 0).mode == 0
    assert FileDigest("a", HA, 0o7777, 0).mode == 0o7777


# --- DigestIndex -----------------------------------------------------------


def test_empty_index() -> None:
    index = DigestIndex()
    assert index.entries == ()
    assert index.by_path() == {}
    assert render_index(index) == ""


def test_index_sorts_entries_by_path() -> None:
    index = DigestIndex([fd("z"), fd("a"), fd("m/x")])
    assert [e.path for e in index.entries] == ["a", "m/x", "z"]


def test_index_accepts_tuple_and_is_hashable_value() -> None:
    assert DigestIndex((fd("a"),)) == DigestIndex([fd("a")])


def test_index_rejects_duplicate_paths() -> None:
    with pytest.raises(DigestIndexError, match="duplicate"):
        DigestIndex([fd("a"), fd("a", HB)])


def test_index_rejects_non_sequence_entries() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex(fd("a"))  # type: ignore[arg-type]


def test_index_rejects_non_record_entries() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex([("a", HA, 0o644, 1)])  # type: ignore[list-item]


def test_by_path_maps_each_path() -> None:
    index = DigestIndex([fd("a"), fd("b", HB)])
    assert index.by_path()["b"].sha256 == HB


# --- build_index -----------------------------------------------------------


def _write(root, rel: str, data: bytes, mode: int | None = None) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if mode is not None:
        os.chmod(target, mode)


def test_build_index_empty_directory(tmp_path) -> None:
    assert build_index(tmp_path) == DigestIndex()


def test_build_index_hashes_files_recursively(tmp_path) -> None:
    _write(tmp_path, "b/two.txt", b"beta")
    _write(tmp_path, "a.txt", b"alpha")
    index = build_index(tmp_path)
    assert [e.path for e in index.entries] == ["a.txt", "b/two.txt"]
    first = index.entries[0]
    assert first.sha256 == HA
    assert first.size == 5
    assert first.mode == stat.S_IMODE(os.lstat(tmp_path / "a.txt").st_mode)


def test_build_index_records_mode_bits(tmp_path) -> None:
    _write(tmp_path, "run.sh", b"alpha", 0o755)
    assert build_index(tmp_path).entries[0].mode == 0o755


def test_build_index_accepts_pathlike_and_str(tmp_path) -> None:
    _write(tmp_path, "a", b"alpha")
    assert build_index(str(tmp_path)) == build_index(tmp_path)


def test_build_index_rejects_missing_root(tmp_path) -> None:
    with pytest.raises(DigestIndexError, match="not a directory"):
        build_index(tmp_path / "missing")


def test_build_index_rejects_file_root(tmp_path) -> None:
    _write(tmp_path, "f", b"x")
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "f")


def test_build_index_rejects_non_path_root() -> None:
    with pytest.raises(DigestIndexError):
        build_index(42)  # type: ignore[arg-type]


def test_build_index_ignores_by_basename_and_full_path(tmp_path) -> None:
    _write(tmp_path, "keep.py", b"alpha")
    _write(tmp_path, "junk.pyc", b"beta")
    _write(tmp_path, "docs/guide.md", b"gamma")
    _write(tmp_path, "docs/skip.md", b"gamma")
    index = build_index(tmp_path, ignore=["*.pyc", "docs/skip.md"])
    assert [e.path for e in index.entries] == ["docs/guide.md", "keep.py"]


def test_build_index_prunes_ignored_directories(tmp_path) -> None:
    _write(tmp_path, "build/out.bin", b"alpha")
    _write(tmp_path, "src/build/inner.txt", b"beta")
    _write(tmp_path, "src/main.py", b"gamma")
    index = build_index(tmp_path, ignore=["build"])
    assert [e.path for e in index.entries] == ["src/main.py"]


def test_build_index_empty_ignore_list_keeps_everything(tmp_path) -> None:
    _write(tmp_path, "a", b"alpha")
    assert len(build_index(tmp_path, ignore=()).entries) == 1


@pytest.mark.parametrize("ignore", ["*.py", [""], [None], [1]])
def test_build_index_rejects_bad_ignore(tmp_path, ignore: object) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, ignore=ignore)  # type: ignore[arg-type]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_build_index_skips_symlinks(tmp_path) -> None:
    _write(tmp_path, "real.txt", b"alpha")
    try:
        os.symlink(tmp_path / "real.txt", tmp_path / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks")
    assert [e.path for e in build_index(tmp_path).entries] == ["real.txt"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_build_index_unreadable_file_raises(tmp_path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can read any file")
    _write(tmp_path, "secret", b"alpha", 0o000)
    try:
        with pytest.raises(DigestIndexError, match="cannot read tree"):
            build_index(tmp_path)
    finally:
        os.chmod(tmp_path / "secret", 0o644)


# --- render / parse --------------------------------------------------------


def test_render_format_is_canonical() -> None:
    index = DigestIndex([fd("b c", HB, 0o600, 4), fd("a", HA, 0o755, 5)])
    assert render_index(index) == f"{HA} 0755 5 a\n{HB} 0600 4 b c\n"


def test_render_then_parse_round_trips() -> None:
    index = DigestIndex([fd("a", HA, 0o755, 5), fd("d/e f", HC, 0, 0)])
    assert parse_index(render_index(index)) == index


def test_parse_empty_text_gives_empty_index() -> None:
    assert parse_index("") == DigestIndex()


@pytest.mark.parametrize(
    "line",
    [
        f"{HA} 0644 5 a",  # missing trailing newline handled separately
        f"{HA[:-1]} 0644 5 a\n",
        f"{HA.upper()} 0644 5 a\n",
        f"{HA} 644 5 a\n",
        f"{HA} 0648 5 a\n",
        f"{HA} 0644 -5 a\n",
        f"{HA} 0644 05 a\n",
        f"{HA} 0644 5\n",
        f"{HA} 0644 5 \n",
        "garbage\n",
        "\n",
    ],
)
def test_parse_rejects_malformed_records(line: str) -> None:
    with pytest.raises(DigestIndexError):
        parse_index(line)


def test_parse_reports_line_number() -> None:
    text = f"{HA} 0644 5 a\nbroken\n"
    with pytest.raises(DigestIndexError, match="line 2"):
        parse_index(text)


def test_parse_requires_trailing_newline() -> None:
    with pytest.raises(DigestIndexError, match="newline"):
        parse_index(f"{HA} 0644 5 a")


def test_parse_rejects_duplicate_records() -> None:
    text = f"{HA} 0644 5 a\n{HB} 0644 4 a\n"
    with pytest.raises(DigestIndexError, match="duplicate"):
        parse_index(text)


def test_parse_rejects_non_string() -> None:
    with pytest.raises(DigestIndexError):
        parse_index(b"")  # type: ignore[arg-type]


def test_render_rejects_non_index() -> None:
    with pytest.raises(DigestIndexError):
        render_index([fd("a")])  # type: ignore[arg-type]


# --- diff_indexes ----------------------------------------------------------


def test_diff_identical_indexes_is_clean() -> None:
    index = DigestIndex([fd("a"), fd("b", HB)])
    diff = diff_indexes(index, index)
    assert diff.is_clean
    assert diff == diff_indexes(index, DigestIndex(tuple(index.entries)))


def test_diff_empty_indexes_is_clean() -> None:
    assert diff_indexes(DigestIndex(), DigestIndex()).is_clean


def test_diff_added_and_removed() -> None:
    old = DigestIndex([fd("gone", HA)])
    new = DigestIndex([fd("fresh", HB)])
    diff = diff_indexes(old, new)
    assert diff.removed == ("gone",)
    assert diff.added == ("fresh",)
    assert diff.renamed == ()
    assert not diff.is_clean


def test_diff_modified_content() -> None:
    diff = diff_indexes(DigestIndex([fd("a", HA)]), DigestIndex([fd("a", HB)]))
    assert diff.modified == ("a",)
    assert diff.added == diff.removed == ()


def test_diff_mode_change_only() -> None:
    diff = diff_indexes(
        DigestIndex([fd("a", HA, 0o644)]),
        DigestIndex([fd("a", HA, 0o755)]),
    )
    assert diff.mode_changed == ("a",)
    assert diff.modified == ()


def test_diff_content_change_takes_precedence_over_mode() -> None:
    diff = diff_indexes(
        DigestIndex([fd("a", HA, 0o644)]),
        DigestIndex([fd("a", HB, 0o755)]),
    )
    assert diff.modified == ("a",)
    assert diff.mode_changed == ()


def test_diff_pairs_rename_by_digest() -> None:
    old = DigestIndex([fd("old/name.txt", HA)])
    new = DigestIndex([fd("new/name.txt", HA)])
    diff = diff_indexes(old, new)
    assert diff.renamed == (("old/name.txt", "new/name.txt"),)
    assert diff.added == ()
    assert diff.removed == ()


def test_diff_duplicate_digests_pair_in_sorted_order() -> None:
    old = DigestIndex([fd("x", HA), fd("y", HA)])
    new = DigestIndex([fd("p", HA), fd("q", HA), fd("r", HA)])
    diff = diff_indexes(old, new)
    assert diff.renamed == (("x", "p"), ("y", "q"))
    assert diff.added == ("r",)
    assert diff.removed == ()


def test_diff_rename_with_mode_change_is_still_rename() -> None:
    diff = diff_indexes(
        DigestIndex([fd("a", HA, 0o644)]),
        DigestIndex([fd("b", HA, 0o755)]),
    )
    assert diff.renamed == (("a", "b"),)


def test_diff_is_deterministic_regardless_of_input_order() -> None:
    old = DigestIndex([fd("c", HC), fd("a", HA), fd("b", HB)])
    new = DigestIndex([fd("z", HB, 0o600), fd("y", HC), fd("x", HA)])
    first = diff_indexes(old, new)
    second = diff_indexes(DigestIndex(list(reversed(old.entries))), new)
    assert first == second
    assert first.renamed == (("a", "x"), ("b", "z"), ("c", "y"))


@pytest.mark.parametrize("old,new", [(None, DigestIndex()), (DigestIndex(), [])])
def test_diff_rejects_non_index(old: object, new: object) -> None:
    with pytest.raises(DigestIndexError):
        diff_indexes(old, new)  # type: ignore[arg-type]


def test_diff_end_to_end_on_trees(tmp_path) -> None:
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    _write(old_root, "keep.txt", b"alpha")
    _write(old_root, "moved.txt", b"beta")
    _write(old_root, "changed.txt", b"gamma")
    _write(old_root, "ignored.log", b"x")
    _write(new_root, "keep.txt", b"alpha")
    _write(new_root, "renamed/moved.txt", b"beta")
    _write(new_root, "changed.txt", b"delta")
    _write(new_root, "ignored.log", b"y")
    diff = diff_indexes(
        build_index(old_root, ignore=["*.log"]),
        build_index(new_root, ignore=["*.log"]),
    )
    assert diff.renamed == (("moved.txt", "renamed/moved.txt"),)
    assert diff.modified == ("changed.txt",)
    assert diff.added == diff.removed == ()
