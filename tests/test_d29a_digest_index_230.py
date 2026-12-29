"""Unit tests for repo_ready.d29a_digest_index_230."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d29a_digest_index_230 import (
    DigestError,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    canonical_json,
    diff_indexes,
    hash_file,
    index_digest,
)

H1 = hashlib.sha256(b"one").hexdigest()
H2 = hashlib.sha256(b"two").hexdigest()
H3 = hashlib.sha256(b"three").hexdigest()


def rec(path: str, sha: str = H1, size: int = 3, mode: int = 0o644) -> FileRecord:
    return FileRecord(path, sha, size, mode)


def write(root: Path, rel: str, data: bytes = b"one", mode: int = 0o644) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    os.chmod(target, mode)


def test_hash_file_matches_hashlib(tmp_path: Path) -> None:
    f = tmp_path / "f.bin"
    f.write_bytes(b"x" * (1 << 17) + b"tail")
    sha, size = hash_file(f)
    assert sha == hashlib.sha256(b"x" * (1 << 17) + b"tail").hexdigest()
    assert size == (1 << 17) + 4


def test_hash_file_empty(tmp_path: Path) -> None:
    f = tmp_path / "empty"
    f.write_bytes(b"")
    assert hash_file(f) == (hashlib.sha256(b"").hexdigest(), 0)


def test_hash_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        hash_file(tmp_path / "nope")


def test_build_index_sorted_and_relative(tmp_path: Path) -> None:
    write(tmp_path, "b/z.txt", b"one", 0o600)
    write(tmp_path, "a.txt", b"two", 0o755)
    write(tmp_path, "b/a.txt", b"one", 0o644)
    index = build_index(tmp_path)
    assert [r.path for r in index] == ["a.txt", "b/a.txt", "b/z.txt"]
    assert index[0] == FileRecord("a.txt", H2, 3, 0o755)
    assert index[2].mode == 0o600


def test_build_index_empty_directory(tmp_path: Path) -> None:
    assert build_index(tmp_path) == ()


def test_build_index_ignore_globs(tmp_path: Path) -> None:
    write(tmp_path, "keep.py")
    write(tmp_path, "skip.log")
    write(tmp_path, "sub/deep.log")
    write(tmp_path, "sub/keep.py")
    assert [r.path for r in build_index(tmp_path, ["*.log"])] == ["keep.py", "sub/keep.py"]
    assert [r.path for r in build_index(tmp_path, ["sub/*"])] == ["keep.py", "skip.log"]
    # a bare name glob also matches the basename of nested files
    assert [r.path for r in build_index(tmp_path, ["keep.py", "*.log"])] == []


def test_build_index_ignore_is_case_sensitive(tmp_path: Path) -> None:
    write(tmp_path, "A.LOG")
    assert [r.path for r in build_index(tmp_path, ["*.log"])] == ["A.LOG"]


def test_build_index_accepts_string_root(tmp_path: Path) -> None:
    write(tmp_path, "x")
    assert len(build_index(str(tmp_path))) == 1


def test_build_index_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(DigestError, match="root"):
        build_index(tmp_path / "missing")


def test_build_index_file_root_raises(tmp_path: Path) -> None:
    write(tmp_path, "f")
    with pytest.raises(DigestError, match="root"):
        build_index(tmp_path / "f")


@pytest.mark.parametrize("ignore", ["*.log", ""])
def test_build_index_rejects_str_or_blank_ignore(tmp_path: Path, ignore: str) -> None:
    with pytest.raises(DigestError):
        build_index(tmp_path, ignore)


@pytest.mark.parametrize("ignore", [[""], ["   "], [None], [1]])
def test_build_index_rejects_bad_glob_items(tmp_path: Path, ignore: list) -> None:
    with pytest.raises(DigestError, match="glob"):
        build_index(tmp_path, ignore)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    write(tmp_path, "real")
    try:
        os.symlink(tmp_path / "real", tmp_path / "link")
    except OSError:
        pytest.skip("symlinks not permitted")
    assert [r.path for r in build_index(tmp_path)] == ["real"]


def test_canonical_json_is_order_independent() -> None:
    a = [rec("b"), rec("a", H2)]
    b = [rec("a", H2), rec("b")]
    assert canonical_json(a) == canonical_json(b)
    assert canonical_json(a) == (
        '[{"mode":420,"path":"a","sha256":"' + H2 + '","size":3},'
        '{"mode":420,"path":"b","sha256":"' + H1 + '","size":3}]'
    )


def test_canonical_json_empty() -> None:
    assert canonical_json([]) == "[]"


def test_index_digest_stable_and_sensitive() -> None:
    base = [rec("a")]
    assert index_digest(base) == index_digest([rec("a")])
    assert index_digest(base) != index_digest([rec("a", H2)])
    assert index_digest(base) != index_digest([rec("a", mode=0o600)])
    assert index_digest([]) == hashlib.sha256(b"[]").hexdigest()


def test_diff_identical_is_empty() -> None:
    d = diff_indexes([rec("a")], [rec("a")])
    assert d == IndexDiff()
    assert d.is_empty


def test_diff_both_empty() -> None:
    assert diff_indexes([], []).is_empty


def test_diff_added_removed_changed_mode() -> None:
    old = [rec("gone"), rec("same"), rec("edit"), rec("chmod")]
    new = [rec("new", H3, 5), rec("same"), rec("edit", H2), rec("chmod", mode=0o755)]
    d = diff_indexes(old, new)
    assert d.added == ("new",)
    assert d.removed == ("gone",)
    assert d.changed == ("edit",)
    assert d.mode_changed == ("chmod",)
    assert d.renamed == ()
    assert not d.is_empty


def test_diff_size_change_counts_as_changed() -> None:
    d = diff_indexes([rec("a", size=3)], [rec("a", size=4)])
    assert d.changed == ("a",)


def test_diff_rename_detected() -> None:
    d = diff_indexes([rec("old.txt")], [rec("new.txt")])
    assert d.renamed == (RenamePair("old.txt", "new.txt"),)
    assert d.added == () and d.removed == ()


def test_diff_rename_requires_same_content() -> None:
    d = diff_indexes([rec("old", H1)], [rec("new", H2)])
    assert d.renamed == ()
    assert d.added == ("new",) and d.removed == ("old",)


def test_diff_rename_pairs_one_to_one_in_sorted_order() -> None:
    old = [rec("x1"), rec("x2")]
    new = [rec("y2"), rec("y1"), rec("y3")]
    d = diff_indexes(old, new)
    assert d.renamed == (RenamePair("x1", "y1"), RenamePair("x2", "y2"))
    assert d.added == ("y3",)
    assert d.removed == ()


def test_diff_rename_with_mode_change_still_paired() -> None:
    d = diff_indexes([rec("a")], [rec("b", mode=0o700)])
    assert d.renamed == (RenamePair("a", "b"),)


def test_diff_empty_to_full_and_back() -> None:
    full = [rec("a"), rec("b", H2)]
    assert diff_indexes([], full).added == ("a", "b")
    assert diff_indexes(full, []).removed == ("a", "b")


def test_diff_is_deterministic() -> None:
    old = [rec("c"), rec("a"), rec("b")]
    new = [rec("e"), rec("d", H2)]
    assert diff_indexes(old, new) == diff_indexes(list(reversed(old)), list(reversed(new)))


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "./a", "a/../b", "a\\b", "a\x00b", "dir/", 5],
)
def test_invalid_paths_rejected(path: object) -> None:
    with pytest.raises(DigestError):
        canonical_json([FileRecord(path, H1, 0, 0o644)])  # type: ignore[arg-type]


@pytest.mark.parametrize("sha", ["", "ABC", H1.upper(), H1[:-1], "g" * 64, 123])
def test_invalid_sha_rejected(sha: object) -> None:
    with pytest.raises(DigestError, match="sha256"):
        index_digest([FileRecord("a", sha, 0, 0o644)])  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [-1, 1.5, True, "3"])
def test_invalid_size_rejected(size: object) -> None:
    with pytest.raises(DigestError, match="size"):
        index_digest([FileRecord("a", H1, size, 0o644)])  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o10000, True, 1.0])
def test_invalid_mode_rejected(mode: object) -> None:
    with pytest.raises(DigestError, match="mode"):
        index_digest([FileRecord("a", H1, 0, mode)])  # type: ignore[arg-type]


def test_boundary_values_accepted() -> None:
    d = diff_indexes([], [FileRecord("a", H1, 0, 0), FileRecord("b", H2, 2**40, 0o7777)])
    assert d.added == ("a", "b")


def test_non_record_rejected() -> None:
    with pytest.raises(DigestError, match="FileRecord"):
        canonical_json([("a", H1, 0, 0o644)])  # type: ignore[list-item]


def test_duplicate_path_rejected() -> None:
    with pytest.raises(DigestError, match="duplicate"):
        diff_indexes([rec("a"), rec("a")], [])
    with pytest.raises(DigestError, match="duplicate"):
        canonical_json([rec("a"), rec("a")])


def test_diff_rejects_invalid_new_side() -> None:
    with pytest.raises(DigestError):
        diff_indexes([], [rec("a", "bad")])


def test_file_record_is_frozen() -> None:
    r = rec("a")
    with pytest.raises(AttributeError):
        r.path = "b"  # type: ignore[misc]
