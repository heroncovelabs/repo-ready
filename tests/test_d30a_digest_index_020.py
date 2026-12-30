import dataclasses
import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d30a_digest_index_020 import (
    FileEntry,
    IndexChange,
    build_index,
    diff_indexes,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()


def write(root: Path, rel: str, data: bytes = b"", mode: int | None = None) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if mode is not None:
        os.chmod(target, mode)
    return target


# --- FileEntry -------------------------------------------------------------


def test_file_entry_defaults_and_is_frozen() -> None:
    entry = FileEntry("a.txt", H_A)
    assert entry.mode == 0o644
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.path = "b"  # type: ignore[misc]


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "a/", "./a", "a/../b", "a\\b", "a\x00b", "a/./b", "..", "."],
)
def test_file_entry_rejects_bad_paths(path: str) -> None:
    with pytest.raises(ValueError):
        FileEntry(path, H_A)


def test_file_entry_rejects_non_str_path() -> None:
    with pytest.raises(TypeError):
        FileEntry(None, H_A)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FileEntry(b"a", H_A)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "digest",
    ["", "abc", H_A.upper(), H_A[:-1] + "g", H_A + "0", " " * 64],
)
def test_file_entry_rejects_bad_digest(digest: str) -> None:
    with pytest.raises(ValueError):
        FileEntry("a", digest)


def test_file_entry_rejects_non_str_digest() -> None:
    with pytest.raises(TypeError):
        FileEntry("a", 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FileEntry("a", bytes.fromhex(H_A))  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o1000, 0o7777, 1000])
def test_file_entry_rejects_out_of_range_mode(mode: int) -> None:
    with pytest.raises(ValueError):
        FileEntry("a", H_A, mode)


@pytest.mark.parametrize("mode", [True, False, "644", 420.0, None])
def test_file_entry_rejects_non_int_mode(mode: object) -> None:
    with pytest.raises(TypeError):
        FileEntry("a", H_A, mode)  # type: ignore[arg-type]


def test_file_entry_accepts_boundary_modes() -> None:
    assert FileEntry("a", H_A, 0).mode == 0
    assert FileEntry("a", H_A, 0o777).mode == 0o777


# --- build_index -----------------------------------------------------------


def test_build_index_empty_directory(tmp_path: Path) -> None:
    assert build_index(tmp_path) == []


def test_build_index_hashes_and_sorts(tmp_path: Path) -> None:
    write(tmp_path, "z.txt", b"alpha")
    write(tmp_path, "a/b.txt", b"beta")
    write(tmp_path, "a/0.txt", b"gamma")
    result = build_index(tmp_path)
    assert result == [
        FileEntry("a/0.txt", H_C, result[0].mode),
        FileEntry("a/b.txt", H_B, result[1].mode),
        FileEntry("z.txt", H_A, result[2].mode),
    ]


def test_build_index_is_deterministic(tmp_path: Path) -> None:
    for i in range(20):
        write(tmp_path, f"d{i % 3}/f{i}.bin", bytes([i]))
    assert build_index(tmp_path) == build_index(tmp_path)


def test_build_index_accepts_str_root(tmp_path: Path) -> None:
    write(tmp_path, "x", b"alpha")
    assert build_index(str(tmp_path)) == [FileEntry("x", H_A, build_index(tmp_path)[0].mode)]


def test_build_index_reports_permission_bits(tmp_path: Path) -> None:
    write(tmp_path, "run.sh", b"alpha", mode=0o755)
    write(tmp_path, "data.txt", b"alpha", mode=0o600)
    modes = {entry.path: entry.mode for entry in build_index(tmp_path)}
    assert modes == {"run.sh": 0o755, "data.txt": 0o600}


def test_build_index_large_file_is_hashed_in_chunks(tmp_path: Path) -> None:
    data = b"x" * (3 * (1 << 20) + 7)
    write(tmp_path, "big.bin", data)
    (entry,) = build_index(tmp_path)
    assert entry.sha256 == hashlib.sha256(data).hexdigest()


def test_build_index_empty_file(tmp_path: Path) -> None:
    write(tmp_path, "empty")
    (entry,) = build_index(tmp_path)
    assert entry.sha256 == hashlib.sha256(b"").hexdigest()


def test_build_index_ignore_by_full_path(tmp_path: Path) -> None:
    write(tmp_path, "keep.py", b"alpha")
    write(tmp_path, "build/out.py", b"beta")
    result = build_index(tmp_path, ["build/*"])
    assert [entry.path for entry in result] == ["keep.py"]


def test_build_index_ignore_by_basename(tmp_path: Path) -> None:
    write(tmp_path, "a/.DS_Store", b"alpha")
    write(tmp_path, "a/b/.DS_Store", b"beta")
    write(tmp_path, "a/real.txt", b"gamma")
    result = build_index(tmp_path, [".DS_Store"])
    assert [entry.path for entry in result] == ["a/real.txt"]


def test_build_index_ignore_accepts_any_iterable(tmp_path: Path) -> None:
    write(tmp_path, "a.log", b"alpha")
    write(tmp_path, "b.tmp", b"beta")
    result = build_index(tmp_path, (pattern for pattern in ["*.log", "*.tmp"]))
    assert result == []


def test_build_index_ignore_no_match_keeps_everything(tmp_path: Path) -> None:
    write(tmp_path, "a.txt", b"alpha")
    assert len(build_index(tmp_path, ["*.log"])) == 1


def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    target = write(tmp_path, "real.txt", b"alpha")
    try:
        os.symlink(target, tmp_path / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    assert [entry.path for entry in build_index(tmp_path)] == ["real.txt"]


def test_build_index_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        build_index(tmp_path / "missing")


def test_build_index_file_root_raises(tmp_path: Path) -> None:
    target = write(tmp_path, "f.txt", b"alpha")
    with pytest.raises(NotADirectoryError):
        build_index(target)


def test_build_index_rejects_single_string_ignore(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, "*.log")  # type: ignore[arg-type]


def test_build_index_rejects_non_str_glob(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, [1])  # type: ignore[list-item]


@pytest.mark.parametrize("pattern", ["", "   "])
def test_build_index_rejects_empty_glob(tmp_path: Path, pattern: str) -> None:
    with pytest.raises(ValueError):
        build_index(tmp_path, [pattern])


# --- diff_indexes ----------------------------------------------------------


def test_diff_identical_indexes_is_empty() -> None:
    index = [FileEntry("a", H_A), FileEntry("b", H_B)]
    assert diff_indexes(index, list(index)) == []


def test_diff_empty_inputs() -> None:
    assert diff_indexes([], []) == []
    assert diff_indexes([], [FileEntry("a", H_A)]) == [IndexChange("added", "a")]
    assert diff_indexes([FileEntry("a", H_A)], []) == [IndexChange("removed", "a")]


def test_diff_added_and_removed() -> None:
    before = [FileEntry("gone", H_A)]
    after = [FileEntry("new", H_B)]
    assert diff_indexes(before, after) == [
        IndexChange("removed", "gone"),
        IndexChange("added", "new"),
    ]


def test_diff_modified_content() -> None:
    before = [FileEntry("a", H_A)]
    after = [FileEntry("a", H_B)]
    assert diff_indexes(before, after) == [IndexChange("modified", "a")]


def test_diff_mode_changed_only() -> None:
    before = [FileEntry("a", H_A, 0o644)]
    after = [FileEntry("a", H_A, 0o755)]
    assert diff_indexes(before, after) == [IndexChange("mode_changed", "a")]


def test_diff_content_and_mode_changed_reports_modified() -> None:
    before = [FileEntry("a", H_A, 0o644)]
    after = [FileEntry("a", H_B, 0o755)]
    assert diff_indexes(before, after) == [IndexChange("modified", "a")]


def test_diff_pairs_rename() -> None:
    before = [FileEntry("old/name.txt", H_A)]
    after = [FileEntry("new/name.txt", H_A)]
    assert diff_indexes(before, after) == [
        IndexChange("renamed", "new/name.txt", "old/name.txt")
    ]


def test_diff_rename_requires_same_mode() -> None:
    before = [FileEntry("a", H_A, 0o644)]
    after = [FileEntry("b", H_A, 0o755)]
    assert diff_indexes(before, after) == [
        IndexChange("removed", "a"),
        IndexChange("added", "b"),
    ]


def test_diff_duplicate_content_pairs_deterministically() -> None:
    before = [FileEntry("x1", H_A), FileEntry("x2", H_A)]
    after = [FileEntry("y1", H_A), FileEntry("y2", H_A), FileEntry("y3", H_A)]
    assert diff_indexes(before, after) == [
        IndexChange("renamed", "y1", "x1"),
        IndexChange("renamed", "y2", "x2"),
        IndexChange("added", "y3"),
    ]


def test_diff_unpaired_hash_stays_added_and_removed() -> None:
    before = [FileEntry("old", H_A)]
    after = [FileEntry("new", H_B)]
    kinds = {change.kind for change in diff_indexes(before, after)}
    assert kinds == {"added", "removed"}


def test_diff_mixed_changes_are_sorted_by_path() -> None:
    before = [
        FileEntry("a", H_A),
        FileEntry("b", H_B),
        FileEntry("moved-src", H_C),
        FileEntry("same", H_A, 0o644),
    ]
    after = [
        FileEntry("b", H_C),
        FileEntry("moved-dst", H_C),
        FileEntry("same", H_A, 0o600),
        FileEntry("zz-new", H_B),
    ]
    assert diff_indexes(before, after) == [
        IndexChange("removed", "a"),
        IndexChange("modified", "b"),
        IndexChange("renamed", "moved-dst", "moved-src"),
        IndexChange("mode_changed", "same"),
        IndexChange("added", "zz-new"),
    ]


def test_diff_accepts_generators() -> None:
    result = diff_indexes(
        (entry for entry in [FileEntry("a", H_A)]),
        (entry for entry in [FileEntry("a", H_B)]),
    )
    assert result == [IndexChange("modified", "a")]


def test_diff_is_deterministic_regardless_of_input_order() -> None:
    before = [FileEntry(f"p{i}", H_A) for i in range(5)]
    after = [FileEntry(f"q{i}", H_A) for i in range(5)]
    assert diff_indexes(before, after) == diff_indexes(
        list(reversed(before)), list(reversed(after))
    )


def test_diff_rejects_duplicate_path() -> None:
    with pytest.raises(ValueError):
        diff_indexes([FileEntry("a", H_A), FileEntry("a", H_B)], [])
    with pytest.raises(ValueError):
        diff_indexes([], [FileEntry("a", H_A), FileEntry("a", H_A)])


def test_diff_rejects_non_entry_items() -> None:
    with pytest.raises(TypeError):
        diff_indexes([("a", H_A)], [])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        diff_indexes([], [None])  # type: ignore[list-item]


def test_index_change_is_frozen() -> None:
    change = IndexChange("added", "a")
    with pytest.raises(dataclasses.FrozenInstanceError):
        change.path = "b"  # type: ignore[misc]


# --- end to end ------------------------------------------------------------


def test_build_and_diff_round_trip(tmp_path: Path) -> None:
    before_dir = tmp_path / "before"
    after_dir = tmp_path / "after"
    write(before_dir, "src/app.py", b"print(1)")
    write(before_dir, "README.md", b"hi")
    write(before_dir, "cache/x.pyc", b"junk")
    write(after_dir, "src/main.py", b"print(1)")
    write(after_dir, "README.md", b"hello")
    write(after_dir, "cache/x.pyc", b"other")

    ignore = ["*.pyc"]
    changes = diff_indexes(
        build_index(before_dir, ignore), build_index(after_dir, ignore)
    )
    assert changes == [
        IndexChange("modified", "README.md"),
        IndexChange("renamed", "src/main.py", "src/app.py"),
    ]
