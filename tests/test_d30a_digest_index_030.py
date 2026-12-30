"""Deterministic tests for repo_ready.d30a_digest_index_030."""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d30a_digest_index_030 import (
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
)

SHA_A = hashlib.sha256(b"alpha\n").hexdigest()
SHA_B = hashlib.sha256(b"beta\n").hexdigest()
SHA_C = hashlib.sha256(b"gamma\n").hexdigest()


def fd(path: str, sha: str = SHA_A, mode: int = 0o644, size: int = 6) -> FileDigest:
    return FileDigest(path, sha, mode, size)


def idx(*entries: FileDigest) -> DigestIndex:
    return DigestIndex(tuple(sorted(entries, key=lambda e: e.path)))


def write(root: Path, rel: str, data: bytes = b"alpha\n", mode: int | None = None) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mode is not None:
        os.chmod(path, mode)
    return path


# ---------------------------------------------------------------- FileDigest


def test_file_digest_accepts_valid_record() -> None:
    record = fd("a/b.txt", mode=0o755, size=0)
    assert record.path == "a/b.txt"
    assert record.mode == 0o755


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "a/./b", "a/../b", "a\\b", "a\x00b", "a/", "."],
)
def test_file_digest_rejects_bad_paths(path: str) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest(path, SHA_A, 0o644, 1)


@pytest.mark.parametrize("path", [None, b"a.txt", 1, ["a"]])
def test_file_digest_rejects_non_str_path(path: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest(path, SHA_A, 0o644, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "sha",
    [
        "",
        SHA_A.upper(),
        SHA_A[:-1],
        SHA_A + "0",
        "g" * 64,
        None,
        bytes.fromhex(SHA_A),
    ],
)
def test_file_digest_rejects_bad_sha(sha: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest("a", sha, 0o644, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o10000, True, 420.0, "644", None])
def test_file_digest_rejects_bad_mode(mode: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest("a", SHA_A, mode, 1)  # type: ignore[arg-type]


def test_file_digest_mode_boundaries() -> None:
    assert FileDigest("a", SHA_A, 0, 0).mode == 0
    assert FileDigest("a", SHA_A, 0o7777, 0).mode == 0o7777


@pytest.mark.parametrize("size", [-1, False, 1.0, "1", None])
def test_file_digest_rejects_bad_size(size: object) -> None:
    with pytest.raises(DigestIndexError):
        FileDigest("a", SHA_A, 0o644, size)  # type: ignore[arg-type]


def test_file_digest_accepts_huge_size_without_overflow() -> None:
    assert FileDigest("a", SHA_A, 0o644, 10**30).size == 10**30


def test_file_digest_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        fd("a").path = "b"  # type: ignore[misc]


# ---------------------------------------------------------------- DigestIndex


def test_empty_index_is_valid() -> None:
    assert len(DigestIndex()) == 0
    assert list(DigestIndex()) == []


def test_index_rejects_list_entries() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex([fd("a")])  # type: ignore[arg-type]


def test_index_rejects_non_record_entries() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex((("a", SHA_A, 0o644, 1),))  # type: ignore[arg-type]


def test_index_rejects_duplicate_paths() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex((fd("a"), fd("a", SHA_B)))


def test_index_rejects_unsorted_entries() -> None:
    with pytest.raises(DigestIndexError):
        DigestIndex((fd("b"), fd("a")))


def test_index_get_and_iteration() -> None:
    index = idx(fd("a"), fd("b", SHA_B))
    assert index.get("b") == fd("b", SHA_B)
    assert index.get("missing") is None
    assert [e.path for e in index] == ["a", "b"]
    with pytest.raises(DigestIndexError):
        index.get(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- build_index


def test_build_index_records_files_sorted(tmp_path: Path) -> None:
    write(tmp_path, "z.txt", b"alpha\n", 0o600)
    write(tmp_path, "sub/a.txt", b"alpha\n", 0o755)
    index = build_index(tmp_path)
    assert [e.path for e in index] == ["sub/a.txt", "z.txt"]
    first, second = index.entries
    assert first.sha256 == SHA_A and first.size == 6 and first.mode == 0o755
    assert second.mode == 0o600


def test_build_index_empty_directory(tmp_path: Path) -> None:
    assert build_index(tmp_path) == DigestIndex()


def test_build_index_accepts_pathlike_and_str(tmp_path: Path) -> None:
    write(tmp_path, "a", b"alpha\n")
    assert build_index(str(tmp_path)) == build_index(tmp_path)


def test_build_index_digest_of_large_file(tmp_path: Path) -> None:
    data = b"x" * (3 * (1 << 16) + 7)
    write(tmp_path, "big", data)
    entry = build_index(tmp_path).entries[0]
    assert entry.sha256 == hashlib.sha256(data).hexdigest()
    assert entry.size == len(data)


def test_build_index_ignores_file_glob(tmp_path: Path) -> None:
    write(tmp_path, "keep.py")
    write(tmp_path, "junk.pyc")
    write(tmp_path, "pkg/mod.pyc")
    assert [e.path for e in build_index(tmp_path, ["*.pyc"])] == ["keep.py"]


def test_build_index_ignores_directory_name_at_any_depth(tmp_path: Path) -> None:
    write(tmp_path, "build/out.txt")
    write(tmp_path, "src/build/out.txt")
    write(tmp_path, "src/main.txt")
    assert [e.path for e in build_index(tmp_path, ["build"])] == ["src/main.txt"]


def test_build_index_ignores_anchored_path(tmp_path: Path) -> None:
    write(tmp_path, "docs/a.md")
    write(tmp_path, "src/docs/b.md")
    assert [e.path for e in build_index(tmp_path, ["docs/*"])] == ["src/docs/b.md"]


def test_build_index_ignore_default_is_empty(tmp_path: Path) -> None:
    write(tmp_path, "a.pyc")
    assert len(build_index(tmp_path)) == 1


def test_build_index_accepts_generator_of_patterns(tmp_path: Path) -> None:
    write(tmp_path, "a.pyc")
    write(tmp_path, "b.txt")
    assert [e.path for e in build_index(tmp_path, (p for p in ["*.pyc"]))] == ["b.txt"]


def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    write(tmp_path, "real.txt")
    os.symlink(tmp_path / "real.txt", tmp_path / "link.txt")
    assert [e.path for e in build_index(tmp_path)] == ["real.txt"]


def test_build_index_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "nope")


def test_build_index_rejects_file_root(tmp_path: Path) -> None:
    path = write(tmp_path, "f.txt")
    with pytest.raises(DigestIndexError):
        build_index(path)


@pytest.mark.parametrize("root", [None, 3, b"/tmp", ["/tmp"], ""])
def test_build_index_rejects_bad_root(root: object) -> None:
    with pytest.raises(DigestIndexError):
        build_index(root)  # type: ignore[arg-type]


@pytest.mark.parametrize("ignore", [None, "*.pyc", b"*.pyc", 5, object()])
def test_build_index_rejects_bad_ignore_container(tmp_path: Path, ignore: object) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, ignore)  # type: ignore[arg-type]


@pytest.mark.parametrize("pattern", ["", None, 1, b"*", "a\x00b"])
def test_build_index_rejects_bad_pattern(tmp_path: Path, pattern: object) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, [pattern])  # type: ignore[list-item]


def test_build_index_rejects_list_inside_patterns(tmp_path: Path) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, [["*.pyc"]])  # type: ignore[list-item]


# ---------------------------------------------------------------- diff_indexes


def test_diff_identical_indexes() -> None:
    index = idx(fd("a"), fd("b", SHA_B))
    diff = diff_indexes(index, index)
    assert diff == IndexDiff()
    assert diff.identical


def test_diff_two_empty_indexes() -> None:
    assert diff_indexes(DigestIndex(), DigestIndex()).identical


def test_diff_added_and_removed() -> None:
    old = idx(fd("a"))
    new = idx(fd("b", SHA_B))
    diff = diff_indexes(old, new)
    assert diff.added == ("b",)
    assert diff.removed == ("a",)
    assert not diff.identical


def test_diff_modified_content() -> None:
    diff = diff_indexes(idx(fd("a")), idx(fd("a", SHA_B)))
    assert diff.modified == ("a",)
    assert diff.mode_changed == ()
    assert diff.renamed == ()


def test_diff_mode_changed_with_check_mode() -> None:
    diff = diff_indexes(idx(fd("a", mode=0o644)), idx(fd("a", mode=0o755)))
    assert diff.mode_changed == ("a",)
    assert diff.modified == ()


def test_diff_mode_ignored_when_check_mode_false() -> None:
    diff = diff_indexes(idx(fd("a", mode=0o644)), idx(fd("a", mode=0o755)), check_mode=False)
    assert diff.identical


def test_diff_content_and_mode_both_reported() -> None:
    diff = diff_indexes(idx(fd("a")), idx(fd("a", SHA_B, mode=0o600)))
    assert diff.modified == ("a",)
    assert diff.mode_changed == ("a",)


def test_diff_rename_pairs_equal_digests() -> None:
    diff = diff_indexes(idx(fd("old.txt")), idx(fd("new.txt")))
    assert diff.renamed == (RenamePair("old.txt", "new.txt", SHA_A),)
    assert diff.added == ()
    assert diff.removed == ()


def test_diff_rename_is_one_to_one() -> None:
    old = idx(fd("a"), fd("b"))
    new = idx(fd("c"), fd("d"))
    diff = diff_indexes(old, new)
    assert diff.renamed == (RenamePair("a", "c", SHA_A), RenamePair("b", "d", SHA_A))
    assert diff.added == ()
    assert diff.removed == ()


def test_diff_rename_leaves_extra_copies_unpaired() -> None:
    old = idx(fd("a"))
    new = idx(fd("b"), fd("c"))
    diff = diff_indexes(old, new)
    assert diff.renamed == (RenamePair("a", "b", SHA_A),)
    assert diff.added == ("c",)
    assert diff.removed == ()


def test_diff_rename_requires_equal_digest() -> None:
    diff = diff_indexes(idx(fd("a", SHA_A)), idx(fd("b", SHA_C)))
    assert diff.renamed == ()
    assert diff.added == ("b",)
    assert diff.removed == ("a",)


def test_diff_rename_pairs_sorted_deterministically() -> None:
    old = idx(fd("z"), fd("m"))
    new = idx(fd("y"), fd("n"))
    diff = diff_indexes(old, new)
    assert diff.renamed == (RenamePair("m", "n", SHA_A), RenamePair("z", "y", SHA_A))


def test_diff_is_deterministic_regardless_of_input_order() -> None:
    old = DigestIndex((fd("a"), fd("c", SHA_B)))
    new = DigestIndex((fd("b", SHA_C), fd("d")))
    assert diff_indexes(old, new) == diff_indexes(old, new)
    assert diff_indexes(old, new).added == ("b",)


def test_diff_result_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        IndexDiff().added = ("x",)  # type: ignore[misc]


@pytest.mark.parametrize("bad", [None, [], (), "x", {}])
def test_diff_rejects_non_index_old(bad: object) -> None:
    with pytest.raises(DigestIndexError):
        diff_indexes(bad, DigestIndex())  # type: ignore[arg-type]


def test_diff_rejects_non_index_new() -> None:
    with pytest.raises(DigestIndexError):
        diff_indexes(DigestIndex(), [fd("a")])  # type: ignore[arg-type]


@pytest.mark.parametrize("flag", [None, 0, 1, "yes"])
def test_diff_rejects_non_bool_check_mode(flag: object) -> None:
    with pytest.raises(DigestIndexError):
        diff_indexes(DigestIndex(), DigestIndex(), check_mode=flag)  # type: ignore[arg-type]


# ---------------------------------------------------------------- end to end


def test_end_to_end_rename_and_modify(tmp_path: Path) -> None:
    old_root = tmp_path / "old"
    new_root = tmp_path / "new"
    write(old_root, "a.txt", b"alpha\n")
    write(old_root, "b.txt", b"beta\n")
    write(old_root, "cache/x.pyc", b"junk")
    write(new_root, "renamed.txt", b"alpha\n")
    write(new_root, "b.txt", b"changed\n")
    diff = diff_indexes(build_index(old_root, ["cache"]), build_index(new_root, ["cache"]))
    assert diff.renamed == (RenamePair("a.txt", "renamed.txt", SHA_A),)
    assert diff.modified == ("b.txt",)
    assert diff.added == () and diff.removed == ()


def test_end_to_end_mode_change_detected(tmp_path: Path) -> None:
    write(tmp_path / "old", "run.sh", b"alpha\n", 0o644)
    write(tmp_path / "new", "run.sh", b"alpha\n", 0o755)
    diff = diff_indexes(build_index(tmp_path / "old"), build_index(tmp_path / "new"))
    assert diff.mode_changed == ("run.sh",)
    assert diff.modified == ()
