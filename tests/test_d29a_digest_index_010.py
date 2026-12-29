"""Deterministic tests for repo_ready.d29a_digest_index_010."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d29a_digest_index_010 import (
    DigestDiff,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    build_index,
    diff_indexes,
)

SHA_A = hashlib.sha256(b"alpha").hexdigest()
SHA_B = hashlib.sha256(b"beta").hexdigest()


def _entry(path: str, sha: str = SHA_A, size: int = 5, mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha, size=size, mode=mode)


def _index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(entries=tuple(sorted(entries, key=lambda e: e.path)))


def _write(root: Path, rel: str, data: bytes, mode: int = 0o644) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    os.chmod(target, mode)


# ---------------------------------------------------------------- FileEntry


def test_file_entry_valid_and_frozen() -> None:
    entry = _entry("a/b.txt")
    assert entry.path == "a/b.txt"
    with pytest.raises(AttributeError):
        entry.path = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "a/./b", "a/../b", "a\\b", "a\x00b", "trailing/"],
)
def test_file_entry_rejects_bad_paths(path: str) -> None:
    with pytest.raises(DigestIndexError):
        _entry(path)


def test_file_entry_rejects_non_str_path() -> None:
    with pytest.raises(TypeError):
        FileEntry(path=1, sha256=SHA_A, size=0, mode=0o644)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "sha",
    ["", "abc", SHA_A.upper(), "g" * 64, SHA_A + "0"],
)
def test_file_entry_rejects_bad_digest(sha: str) -> None:
    with pytest.raises(DigestIndexError):
        _entry("x", sha=sha)


def test_file_entry_rejects_non_str_digest() -> None:
    with pytest.raises(TypeError):
        FileEntry(path="x", sha256=None, size=0, mode=0o644)  # type: ignore[arg-type]


def test_file_entry_size_boundaries() -> None:
    assert _entry("x", size=0).size == 0
    with pytest.raises(DigestIndexError):
        _entry("x", size=-1)
    with pytest.raises(TypeError):
        _entry("x", size=True)  # bool is not an int here
    with pytest.raises(TypeError):
        _entry("x", size=1.0)  # type: ignore[arg-type]


def test_file_entry_mode_boundaries() -> None:
    assert _entry("x", mode=0).mode == 0
    assert _entry("x", mode=0o7777).mode == 0o7777
    with pytest.raises(DigestIndexError):
        _entry("x", mode=-1)
    with pytest.raises(DigestIndexError):
        _entry("x", mode=0o10000)
    with pytest.raises(TypeError):
        _entry("x", mode=False)
    with pytest.raises(TypeError):
        _entry("x", mode="644")  # type: ignore[arg-type]


# ---------------------------------------------------------------- DigestIndex


def test_index_empty_and_len() -> None:
    index = DigestIndex(entries=())
    assert len(index) == 0
    assert index.get("anything") is None


def test_index_get_returns_entry() -> None:
    index = _index(_entry("a"), _entry("b", sha=SHA_B))
    found = index.get("b")
    assert found is not None and found.sha256 == SHA_B


def test_index_rejects_list_entries() -> None:
    with pytest.raises(TypeError):
        DigestIndex(entries=[_entry("a")])  # type: ignore[arg-type]


def test_index_rejects_non_entry_members() -> None:
    with pytest.raises(TypeError):
        DigestIndex(entries=("a",))  # type: ignore[arg-type]


def test_index_rejects_unsorted_entries() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex(entries=(_entry("b"), _entry("a")))


def test_index_rejects_duplicate_paths() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex(entries=(_entry("a"), _entry("a")))


# ---------------------------------------------------------------- build_index


def test_build_index_empty_directory(tmp_path: Path) -> None:
    assert build_index(tmp_path) == DigestIndex(entries=())


def test_build_index_hashes_and_sorts(tmp_path: Path) -> None:
    _write(tmp_path, "z.txt", b"alpha", mode=0o600)
    _write(tmp_path, "sub/a.txt", b"beta", mode=0o755)
    _write(tmp_path, "b.txt", b"")

    index = build_index(tmp_path)

    assert [e.path for e in index.entries] == ["b.txt", "sub/a.txt", "z.txt"]
    by_path = {e.path: e for e in index.entries}
    assert by_path["z.txt"] == FileEntry("z.txt", SHA_A, 5, 0o600)
    assert by_path["sub/a.txt"].sha256 == SHA_B
    assert by_path["sub/a.txt"].mode == 0o755
    assert by_path["b.txt"].size == 0
    assert by_path["b.txt"].sha256 == hashlib.sha256(b"").hexdigest()


def test_build_index_is_deterministic(tmp_path: Path) -> None:
    _write(tmp_path, "one", b"1")
    _write(tmp_path, "two/three", b"3")
    assert build_index(tmp_path) == build_index(tmp_path)


def test_build_index_large_file_chunked(tmp_path: Path) -> None:
    payload = b"x" * ((1 << 16) * 2 + 7)
    _write(tmp_path, "big.bin", payload)
    entry = build_index(tmp_path).entries[0]
    assert entry.size == len(payload)
    assert entry.sha256 == hashlib.sha256(payload).hexdigest()


def test_build_index_accepts_str_root(tmp_path: Path) -> None:
    _write(tmp_path, "f", b"alpha")
    assert build_index(str(tmp_path)) == build_index(tmp_path)


def test_build_index_ignore_by_basename(tmp_path: Path) -> None:
    _write(tmp_path, "keep.txt", b"alpha")
    _write(tmp_path, "deep/skip.log", b"beta")
    index = build_index(tmp_path, ignore=["*.log"])
    assert [e.path for e in index.entries] == ["keep.txt"]


def test_build_index_ignore_by_relative_path(tmp_path: Path) -> None:
    _write(tmp_path, "docs/a.md", b"alpha")
    _write(tmp_path, "src/a.md", b"beta")
    index = build_index(tmp_path, ignore=["docs/*"])
    assert [e.path for e in index.entries] == ["src/a.md"]


def test_build_index_ignore_pattern_with_slash_not_matched_by_basename(tmp_path: Path) -> None:
    _write(tmp_path, "x/build.txt", b"alpha")
    index = build_index(tmp_path, ignore=["other/build.txt"])
    assert [e.path for e in index.entries] == ["x/build.txt"]


def test_build_index_ignore_prunes_directories(tmp_path: Path) -> None:
    _write(tmp_path, "cache/inner/f.txt", b"alpha")
    _write(tmp_path, "keep.txt", b"beta")
    index = build_index(tmp_path, ignore=["cache"])
    assert [e.path for e in index.entries] == ["keep.txt"]


def test_build_index_ignore_accepts_generator(tmp_path: Path) -> None:
    _write(tmp_path, "a.tmp", b"alpha")
    _write(tmp_path, "b.txt", b"beta")
    index = build_index(tmp_path, ignore=(p for p in ["*.tmp"]))
    assert [e.path for e in index.entries] == ["b.txt"]


def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    _write(real, "f.txt", b"alpha")
    root = tmp_path / "root"
    root.mkdir()
    _write(root, "own.txt", b"beta")
    os.symlink(real / "f.txt", root / "link.txt")
    os.symlink(real, root / "linkdir")
    index = build_index(root)
    assert [e.path for e in index.entries] == ["own.txt"]


def test_build_index_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "missing")


def test_build_index_file_root_raises(tmp_path: Path) -> None:
    _write(tmp_path, "f", b"alpha")
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "f")


def test_build_index_rejects_string_ignore(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore="*.log")  # type: ignore[arg-type]


def test_build_index_rejects_non_str_glob(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore=[1])  # type: ignore[list-item]


@pytest.mark.parametrize("glob", ["", "   "])
def test_build_index_rejects_empty_glob(tmp_path: Path, glob: str) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, ignore=[glob])


# ---------------------------------------------------------------- diff_indexes


def test_diff_identical_is_clean() -> None:
    index = _index(_entry("a"), _entry("b", sha=SHA_B))
    diff = diff_indexes(index, index)
    assert diff.is_clean
    assert diff == DigestDiff((), (), (), (), ())


def test_diff_empty_indexes_are_clean() -> None:
    empty = DigestIndex(entries=())
    assert diff_indexes(empty, empty).is_clean


def test_diff_added_and_removed() -> None:
    old = _index(_entry("gone", sha=SHA_B, size=4))
    new = _index(_entry("fresh", sha=SHA_A))
    diff = diff_indexes(old, new)
    assert diff.added == ("fresh",)
    assert diff.removed == ("gone",)
    assert diff.renamed == ()
    assert not diff.is_clean


def test_diff_modified_content() -> None:
    old = _index(_entry("a", sha=SHA_A, size=5))
    new = _index(_entry("a", sha=SHA_B, size=5))
    assert diff_indexes(old, new).modified == ("a",)


def test_diff_modified_size_only() -> None:
    old = _index(_entry("a", size=5))
    new = _index(_entry("a", size=6))
    assert diff_indexes(old, new).modified == ("a",)


def test_diff_mode_changed() -> None:
    old = _index(_entry("run.sh", mode=0o644))
    new = _index(_entry("run.sh", mode=0o755))
    diff = diff_indexes(old, new)
    assert diff.mode_changed == ("run.sh",)
    assert diff.modified == ()


def test_diff_mode_ignored_when_check_mode_false() -> None:
    old = _index(_entry("run.sh", mode=0o644))
    new = _index(_entry("run.sh", mode=0o755))
    assert diff_indexes(old, new, check_mode=False).is_clean


def test_diff_modified_takes_precedence_over_mode() -> None:
    old = _index(_entry("a", sha=SHA_A, mode=0o644))
    new = _index(_entry("a", sha=SHA_B, mode=0o600))
    diff = diff_indexes(old, new)
    assert diff.modified == ("a",)
    assert diff.mode_changed == ()


def test_diff_rename_detected() -> None:
    old = _index(_entry("old/name.txt"))
    new = _index(_entry("new/name.txt"))
    diff = diff_indexes(old, new)
    assert diff.renamed == (("old/name.txt", "new/name.txt"),)
    assert diff.added == ()
    assert diff.removed == ()


def test_diff_rename_requires_same_mode_when_checking_mode() -> None:
    old = _index(_entry("a", mode=0o644))
    new = _index(_entry("b", mode=0o755))
    diff = diff_indexes(old, new)
    assert diff.renamed == ()
    assert diff.added == ("b",)
    assert diff.removed == ("a",)


def test_diff_rename_ignores_mode_when_check_mode_false() -> None:
    old = _index(_entry("a", mode=0o644))
    new = _index(_entry("b", mode=0o755))
    diff = diff_indexes(old, new, check_mode=False)
    assert diff.renamed == (("a", "b"),)


def test_diff_detect_renames_false_reports_add_and_remove() -> None:
    old = _index(_entry("a"))
    new = _index(_entry("b"))
    diff = diff_indexes(old, new, detect_renames=False)
    assert diff.renamed == ()
    assert diff.added == ("b",)
    assert diff.removed == ("a",)


def test_diff_duplicate_content_pairs_deterministically() -> None:
    old = _index(_entry("x1"), _entry("x2"))
    new = _index(_entry("y1"), _entry("y2"), _entry("y3"))
    diff = diff_indexes(old, new)
    assert diff.renamed == (("x1", "y1"), ("x2", "y2"))
    assert diff.added == ("y3",)
    assert diff.removed == ()


def test_diff_rename_is_not_double_counted_as_modified() -> None:
    old = _index(_entry("a"), _entry("b", sha=SHA_B, size=4))
    new = _index(_entry("a"), _entry("c", sha=SHA_B, size=4))
    diff = diff_indexes(old, new)
    assert diff.renamed == (("b", "c"),)
    assert diff.modified == ()


def test_diff_is_order_independent_of_input_construction() -> None:
    first = diff_indexes(_index(_entry("a"), _entry("c")), _index(_entry("b"), _entry("d")))
    second = diff_indexes(_index(_entry("c"), _entry("a")), _index(_entry("d"), _entry("b")))
    assert first == second


def test_diff_rejects_non_index_inputs() -> None:
    index = DigestIndex(entries=())
    with pytest.raises(TypeError):
        diff_indexes(None, index)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        diff_indexes(index, [])  # type: ignore[arg-type]


def test_diff_end_to_end_on_disk(tmp_path: Path) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    _write(old_dir, "keep.txt", b"alpha")
    _write(old_dir, "moved.txt", b"beta")
    _write(old_dir, "edit.txt", b"gamma")
    _write(old_dir, "ignored.log", b"noise")
    _write(new_dir, "keep.txt", b"alpha")
    _write(new_dir, "renamed.txt", b"beta")
    _write(new_dir, "edit.txt", b"changed")
    _write(new_dir, "ignored.log", b"other noise")

    diff = diff_indexes(
        build_index(old_dir, ignore=["*.log"]),
        build_index(new_dir, ignore=["*.log"]),
    )
    assert diff.renamed == (("moved.txt", "renamed.txt"),)
    assert diff.modified == ("edit.txt",)
    assert diff.added == ()
    assert diff.removed == ()
    assert diff.mode_changed == ()
