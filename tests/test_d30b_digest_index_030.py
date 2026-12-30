"""Unit tests for repo_ready.d30b_digest_index_030."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d30b_digest_index_030 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    canonical_text,
    diff_indexes,
    index_digest,
)

H_A = hashlib.sha256(b"a").hexdigest()
H_B = hashlib.sha256(b"b").hexdigest()
H_C = hashlib.sha256(b"c").hexdigest()


def _entry(path: str, sha: str = H_A, size: int = 1, mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha, size=size, mode=mode)


def _write(root: Path, rel: str, data: bytes = b"x", mode: int | None = None) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if mode is not None:
        os.chmod(target, mode)
    return target


# ---------------------------------------------------------------- FileEntry


def test_file_entry_valid_and_frozen():
    entry = _entry("src/a.py")
    assert entry.path == "src/a.py"
    with pytest.raises(AttributeError):
        entry.size = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "a/./b", "a/../b", "a\\b", "a\nb", "a\rb", "a\x00b", "..", "."],
)
def test_file_entry_rejects_bad_paths(path):
    with pytest.raises(DigestIndexError):
        _entry(path)


def test_file_entry_rejects_non_str_path():
    with pytest.raises(TypeError):
        FileEntry(path=b"a", sha256=H_A, size=1, mode=0o644)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "sha",
    ["", "abc", H_A.upper(), H_A[:-1] + "g", H_A + "0"],
)
def test_file_entry_rejects_bad_sha(sha):
    with pytest.raises(DigestIndexError):
        _entry("a", sha=sha)


def test_file_entry_rejects_non_str_sha():
    with pytest.raises(TypeError):
        FileEntry(path="a", sha256=None, size=1, mode=0o644)  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [-1, -100])
def test_file_entry_rejects_negative_size(size):
    with pytest.raises(DigestIndexError):
        _entry("a", size=size)


def test_file_entry_accepts_zero_size():
    assert _entry("a", size=0).size == 0


@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_file_entry_rejects_non_int_size(value):
    with pytest.raises(TypeError):
        _entry("a", size=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o10000])
def test_file_entry_rejects_mode_out_of_range(mode):
    with pytest.raises(DigestIndexError):
        _entry("a", mode=mode)


def test_file_entry_mode_boundaries_accepted():
    assert _entry("a", mode=0).mode == 0
    assert _entry("a", mode=0o7777).mode == 0o7777


def test_file_entry_rejects_bool_mode():
    with pytest.raises(TypeError):
        _entry("a", mode=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------- DigestIndex


def test_digest_index_default_is_empty():
    index = DigestIndex()
    assert index.entries == ()
    assert index.paths() == ()
    assert canonical_text(index) == ""


def test_digest_index_sorts_entries_by_path():
    index = DigestIndex((_entry("z"), _entry("a/b"), _entry("a")))
    assert index.paths() == ("a", "a/b", "z")


def test_digest_index_order_independent_equality():
    one = DigestIndex((_entry("x"), _entry("y")))
    two = DigestIndex((_entry("y"), _entry("x")))
    assert one == two
    assert index_digest(one) == index_digest(two)


def test_digest_index_rejects_duplicates():
    with pytest.raises(DigestIndexError):
        DigestIndex((_entry("a"), _entry("a", sha=H_B)))


def test_digest_index_rejects_list_and_non_entries():
    with pytest.raises(TypeError):
        DigestIndex([_entry("a")])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        DigestIndex(("a",))  # type: ignore[arg-type]


# ---------------------------------------------------------------- canonical


def test_canonical_text_format():
    index = DigestIndex((_entry("b", sha=H_B, size=2, mode=0o755), _entry("a")))
    assert canonical_text(index) == (
        f"{H_A}  0644  1  a\n"
        f"{H_B}  0755  2  b\n"
    )


def test_index_digest_is_sha256_of_canonical_text():
    index = DigestIndex((_entry("a"),))
    expected = hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()
    assert index_digest(index) == expected
    assert len(index_digest(index)) == 64


def test_index_digest_changes_with_content_mode_size_and_path():
    base = DigestIndex((_entry("a"),))
    variants = [
        DigestIndex((_entry("a", sha=H_B),)),
        DigestIndex((_entry("a", size=2),)),
        DigestIndex((_entry("a", mode=0o755),)),
        DigestIndex((_entry("b"),)),
    ]
    digests = {index_digest(base)} | {index_digest(v) for v in variants}
    assert len(digests) == 5


def test_canonical_text_rejects_wrong_type():
    with pytest.raises(TypeError):
        canonical_text("not an index")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        index_digest(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- build_index


def test_build_index_empty_directory(tmp_path):
    index = build_index(tmp_path)
    assert index.entries == ()


def test_build_index_records_files(tmp_path):
    _write(tmp_path, "b.txt", b"hello")
    _write(tmp_path, "sub/a.txt", b"")
    index = build_index(tmp_path)
    assert index.paths() == ("b.txt", "sub/a.txt")
    first = index.entries[0]
    assert first.sha256 == hashlib.sha256(b"hello").hexdigest()
    assert first.size == 5
    assert index.entries[1].size == 0
    assert index.entries[1].sha256 == hashlib.sha256(b"").hexdigest()


def test_build_index_records_permission_bits(tmp_path):
    _write(tmp_path, "run.sh", b"#!/bin/sh", mode=0o755)
    _write(tmp_path, "data.txt", b"d", mode=0o600)
    modes = {e.path: e.mode for e in build_index(tmp_path).entries}
    assert modes == {"run.sh": 0o755, "data.txt": 0o600}


def test_build_index_accepts_str_and_pathlike(tmp_path):
    _write(tmp_path, "f", b"1")
    assert build_index(str(tmp_path)) == build_index(tmp_path)


def test_build_index_large_file_streams(tmp_path):
    data = b"z" * (3 * (1 << 16) + 7)
    _write(tmp_path, "big.bin", data)
    entry = build_index(tmp_path).entries[0]
    assert entry.size == len(data)
    assert entry.sha256 == hashlib.sha256(data).hexdigest()


def test_build_index_ignore_by_basename(tmp_path):
    _write(tmp_path, "keep.py")
    _write(tmp_path, "pkg/mod.pyc")
    _write(tmp_path, "pkg/inner/x.pyc")
    index = build_index(tmp_path, ignore=["*.pyc"])
    assert index.paths() == ("keep.py",)


def test_build_index_ignore_by_relative_path(tmp_path):
    _write(tmp_path, "docs/a.md")
    _write(tmp_path, "src/docs/b.md")
    index = build_index(tmp_path, ignore=["docs/*"])
    assert index.paths() == ("src/docs/b.md",)


def test_build_index_ignore_prunes_directory(tmp_path):
    _write(tmp_path, "build/out.bin")
    _write(tmp_path, "build/deep/out2.bin")
    _write(tmp_path, "src/main.py")
    index = build_index(tmp_path, ignore=["build"])
    assert index.paths() == ("src/main.py",)


def test_build_index_multiple_patterns_and_no_match(tmp_path):
    _write(tmp_path, "a.log")
    _write(tmp_path, "b.tmp")
    _write(tmp_path, "c.txt")
    assert build_index(tmp_path, ignore=("*.log", "*.tmp")).paths() == ("c.txt",)
    assert build_index(tmp_path, ignore=["*.nomatch"]).paths() == (
        "a.log", "b.tmp", "c.txt",
    )


def test_build_index_ignore_accepts_generator(tmp_path):
    _write(tmp_path, "a.log")
    _write(tmp_path, "b.txt")
    index = build_index(tmp_path, ignore=(p for p in ["*.log"]))
    assert index.paths() == ("b.txt",)


def test_build_index_is_deterministic(tmp_path):
    for name in ["z", "m/a", "a/b/c", "a/a"]:
        _write(tmp_path, name, name.encode())
    first = index_digest(build_index(tmp_path))
    second = index_digest(build_index(tmp_path))
    assert first == second


def test_build_index_skips_symlinks(tmp_path):
    _write(tmp_path, "real.txt", b"r")
    link = tmp_path / "link.txt"
    try:
        os.symlink(tmp_path / "real.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported here")
    assert build_index(tmp_path).paths() == ("real.txt",)


def test_build_index_missing_root_raises(tmp_path):
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "missing")


def test_build_index_file_root_raises(tmp_path):
    target = _write(tmp_path, "f.txt")
    with pytest.raises(DigestIndexError):
        build_index(target)


def test_build_index_rejects_non_path_root():
    with pytest.raises(TypeError):
        build_index(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_index(42)  # type: ignore[arg-type]


def test_build_index_rejects_str_ignore(tmp_path):
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore="*.pyc")  # type: ignore[arg-type]


def test_build_index_rejects_non_str_pattern(tmp_path):
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore=[1])  # type: ignore[list-item]


@pytest.mark.parametrize("pattern", ["", "a\x00b"])
def test_build_index_rejects_invalid_pattern(tmp_path, pattern):
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, ignore=[pattern])


# ---------------------------------------------------------------- diff


def _index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(tuple(entries))


def test_diff_identical_indexes_not_changed():
    idx = _index(_entry("a"), _entry("b", sha=H_B))
    diff = diff_indexes(idx, idx)
    assert diff == IndexDiff((), (), (), (), ())
    assert diff.changed is False


def test_diff_two_empty_indexes():
    diff = diff_indexes(DigestIndex(), DigestIndex())
    assert not diff.changed
    assert diff.renamed == ()


def test_diff_added_and_removed():
    old = _index(_entry("gone", sha=H_B))
    new = _index(_entry("new", sha=H_C))
    diff = diff_indexes(old, new)
    assert diff.added == ("new",)
    assert diff.removed == ("gone",)
    assert diff.renamed == ()
    assert diff.changed


def test_diff_modified_by_content_and_size():
    old = _index(_entry("a"), _entry("b", size=1))
    new = _index(_entry("a", sha=H_B), _entry("b", size=9))
    diff = diff_indexes(old, new)
    assert diff.modified == ("a", "b")
    assert diff.mode_changed == ()


def test_diff_mode_changed_only():
    old = _index(_entry("run", mode=0o644))
    new = _index(_entry("run", mode=0o755))
    diff = diff_indexes(old, new)
    assert diff.mode_changed == ("run",)
    assert diff.modified == ()
    assert diff.changed


def test_diff_mode_and_content_both_reported():
    old = _index(_entry("a", mode=0o644))
    new = _index(_entry("a", sha=H_B, mode=0o600))
    diff = diff_indexes(old, new)
    assert diff.modified == ("a",)
    assert diff.mode_changed == ("a",)


def test_diff_rename_pairs_same_content_and_mode():
    old = _index(_entry("old/name.txt", sha=H_B))
    new = _index(_entry("new/name.txt", sha=H_B))
    diff = diff_indexes(old, new)
    assert diff.renamed == (RenamePair(old="old/name.txt", new="new/name.txt"),)
    assert diff.added == ()
    assert diff.removed == ()


def test_diff_rename_not_paired_when_mode_differs():
    old = _index(_entry("a", sha=H_B, mode=0o644))
    new = _index(_entry("b", sha=H_B, mode=0o755))
    diff = diff_indexes(old, new)
    assert diff.renamed == ()
    assert diff.added == ("b",)
    assert diff.removed == ("a",)


def test_diff_rename_pairing_is_one_to_one_in_sorted_order():
    old = _index(_entry("x2", sha=H_A), _entry("x1", sha=H_A))
    new = _index(_entry("y2", sha=H_A), _entry("y1", sha=H_A), _entry("y3", sha=H_A))
    diff = diff_indexes(old, new)
    assert diff.renamed == (
        RenamePair(old="x1", new="y1"),
        RenamePair(old="x2", new="y2"),
    )
    assert diff.added == ("y3",)
    assert diff.removed == ()


def test_diff_extra_removed_copy_stays_removed():
    old = _index(_entry("p", sha=H_A), _entry("q", sha=H_A))
    new = _index(_entry("r", sha=H_A))
    diff = diff_indexes(old, new)
    assert diff.renamed == (RenamePair(old="p", new="r"),)
    assert diff.removed == ("q",)
    assert diff.added == ()


def test_diff_result_is_deterministic():
    old = _index(_entry("a", sha=H_A), _entry("m", sha=H_B))
    new = _index(_entry("z", sha=H_A), _entry("m", sha=H_C))
    assert diff_indexes(old, new) == diff_indexes(old, new)


def test_diff_end_to_end_with_build_index(tmp_path):
    before = tmp_path / "before"
    after = tmp_path / "after"
    _write(before, "keep.txt", b"same")
    _write(before, "moved.txt", b"payload")
    _write(before, "edit.txt", b"v1")
    _write(before, "gone.txt", b"bye")
    _write(after, "keep.txt", b"same")
    _write(after, "renamed/moved.txt", b"payload")
    _write(after, "edit.txt", b"v2")
    _write(after, "fresh.txt", b"new")
    diff = diff_indexes(build_index(before), build_index(after))
    assert diff.renamed == (RenamePair(old="moved.txt", new="renamed/moved.txt"),)
    assert diff.modified == ("edit.txt",)
    assert diff.removed == ("gone.txt",)
    assert diff.added == ("fresh.txt",)


def test_diff_rejects_wrong_types():
    idx = DigestIndex()
    with pytest.raises(TypeError):
        diff_indexes(None, idx)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        diff_indexes(idx, [])  # type: ignore[arg-type]
