import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d28f_digest_index_250 import (
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
)

SHA_A = hashlib.sha256(b"alpha\n").hexdigest()
SHA_B = hashlib.sha256(b"beta\n").hexdigest()
SHA_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, sha: str = SHA_A, mode: int = 0o644, size: int = 6) -> FileRecord:
    return FileRecord(path=path, sha256=sha, mode=mode, size=size)


def write(root: Path, rel: str, data: bytes, mode: int = 0o644) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    os.chmod(target, mode)
    return target


# ---------- FileRecord validation ----------


def test_record_accepts_boundary_values() -> None:
    record = FileRecord(path="a", sha256="0" * 64, mode=0, size=0)
    assert record.mode == 0 and record.size == 0
    top = FileRecord(path="a/b.txt", sha256="f" * 64, mode=0o777, size=10)
    assert top.mode == 0o777


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a\\b", "a/../b", "a//b", "./a", "a/./b", "a\x00b", 3],
)
def test_record_rejects_bad_paths(path: object) -> None:
    with pytest.raises(ValueError):
        FileRecord(path=path, sha256=SHA_A, mode=0o644, size=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("sha", ["", "A" * 64, "a" * 63, "g" * 64, "a" * 65, None])
def test_record_rejects_bad_digest(sha: object) -> None:
    with pytest.raises(ValueError):
        FileRecord(path="a", sha256=sha, mode=0o644, size=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o1000, True, "644", 1.0])
def test_record_rejects_bad_mode(mode: object) -> None:
    with pytest.raises(ValueError):
        FileRecord(path="a", sha256=SHA_A, mode=mode, size=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [-1, False, "1", 1.5])
def test_record_rejects_bad_size(size: object) -> None:
    with pytest.raises(ValueError):
        FileRecord(path="a", sha256=SHA_A, mode=0o644, size=size)  # type: ignore[arg-type]


# ---------- build_index ----------


def test_build_index_hashes_sorts_and_records_mode(tmp_path: Path) -> None:
    write(tmp_path, "b.txt", b"beta\n", 0o600)
    write(tmp_path, "sub/a.txt", b"alpha\n", 0o755)
    write(tmp_path, "a.txt", b"alpha\n", 0o644)
    index = build_index(tmp_path)
    assert index == (
        FileRecord("a.txt", SHA_A, 0o644, 6),
        FileRecord("b.txt", SHA_B, 0o600, 5),
        FileRecord("sub/a.txt", SHA_A, 0o755, 6),
    )


def test_build_index_empty_directory(tmp_path: Path) -> None:
    assert build_index(tmp_path) == ()


def test_build_index_empty_file_digest(tmp_path: Path) -> None:
    write(tmp_path, "empty", b"", 0o644)
    (record,) = build_index(tmp_path)
    assert record.sha256 == hashlib.sha256(b"").hexdigest()
    assert record.size == 0


def test_build_index_ignore_by_basename_and_path(tmp_path: Path) -> None:
    write(tmp_path, "keep.py", b"alpha\n")
    write(tmp_path, "skip.pyc", b"beta\n")
    write(tmp_path, "pkg/mod.pyc", b"gamma\n")
    write(tmp_path, "pkg/mod.py", b"alpha\n")
    index = build_index(tmp_path, ignore=["*.pyc", "pkg/mod.py"])
    assert [r.path for r in index] == ["keep.py"]


def test_build_index_ignore_is_case_sensitive(tmp_path: Path) -> None:
    write(tmp_path, "README.md", b"alpha\n")
    assert [r.path for r in build_index(tmp_path, ignore=["*.MD"])] == ["README.md"]
    assert [r.path for r in build_index(tmp_path, ignore=["*.md"])] == []


def test_build_index_accepts_pathlike_root(tmp_path: Path) -> None:
    write(tmp_path, "a", b"alpha\n")
    assert build_index(str(tmp_path)) == build_index(tmp_path)


def test_build_index_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_index(tmp_path / "missing")


def test_build_index_rejects_file_root(tmp_path: Path) -> None:
    target = write(tmp_path, "a", b"alpha\n")
    with pytest.raises(ValueError):
        build_index(target)


def test_build_index_rejects_non_path_root() -> None:
    with pytest.raises(ValueError):
        build_index(42)  # type: ignore[arg-type]


@pytest.mark.parametrize("pattern", ["", "   ", 7])
def test_build_index_rejects_bad_ignore_pattern(tmp_path: Path, pattern: object) -> None:
    with pytest.raises(ValueError):
        build_index(tmp_path, ignore=[pattern])  # type: ignore[list-item]


def test_build_index_rejects_single_string_ignore(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_index(tmp_path, ignore="*.pyc")


def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    target = write(tmp_path, "real.txt", b"alpha\n")
    try:
        os.symlink(target, tmp_path / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unsupported")
    assert [r.path for r in build_index(tmp_path)] == ["real.txt"]


# ---------- diff_indexes ----------


def test_diff_identical_indexes_is_empty() -> None:
    index = (rec("a"), rec("b", SHA_B))
    assert diff_indexes(index, index) == IndexDiff((), (), (), (), ())


def test_diff_both_empty() -> None:
    assert diff_indexes([], []) == IndexDiff((), (), (), (), ())


def test_diff_added_and_removed() -> None:
    result = diff_indexes([rec("gone", SHA_A)], [rec("new", SHA_B)])
    assert result == IndexDiff(added=("new",), removed=("gone",), modified=(), mode_changed=(), renamed=())


def test_diff_modified_content() -> None:
    result = diff_indexes([rec("a", SHA_A)], [rec("a", SHA_B)])
    assert result.modified == ("a",)
    assert result.added == () and result.removed == () and result.renamed == ()


def test_diff_mode_changed_only() -> None:
    result = diff_indexes([rec("a", mode=0o644)], [rec("a", mode=0o755)])
    assert result.mode_changed == ("a",)
    assert result.modified == ()


def test_diff_size_only_change_is_not_reported() -> None:
    result = diff_indexes([rec("a", size=6)], [rec("a", size=6)])
    assert result == IndexDiff((), (), (), (), ())


def test_diff_rename_detected_with_same_digest() -> None:
    result = diff_indexes([rec("old/name.txt", SHA_A)], [rec("new/name.txt", SHA_A)])
    assert result == IndexDiff(
        added=(),
        removed=(),
        modified=(),
        mode_changed=(),
        renamed=(RenamePair("old/name.txt", "new/name.txt", SHA_A),),
    )


def test_diff_rename_pairs_in_sorted_order() -> None:
    old = [rec("x2", SHA_A), rec("x1", SHA_A), rec("y", SHA_B)]
    new = [rec("z", SHA_A), rec("w", SHA_A), rec("q", SHA_C)]
    result = diff_indexes(old, new)
    assert result.renamed == (
        RenamePair("x1", "w", SHA_A),
        RenamePair("x2", "z", SHA_A),
    )
    assert result.removed == ("y",)
    assert result.added == ("q",)


def test_diff_extra_copy_stays_added_or_removed() -> None:
    result = diff_indexes([rec("a", SHA_A)], [rec("b", SHA_A), rec("c", SHA_A)])
    assert result.renamed == (RenamePair("a", "b", SHA_A),)
    assert result.added == ("c",)
    assert result.removed == ()


def test_diff_renamed_and_mode_change_on_same_path_not_paired() -> None:
    result = diff_indexes([rec("a", SHA_A)], [rec("a", SHA_A, mode=0o600)])
    assert result.renamed == ()
    assert result.mode_changed == ("a",)


def test_diff_accepts_generators() -> None:
    old = (r for r in [rec("a")])
    new = (r for r in [rec("a", SHA_B)])
    assert diff_indexes(old, new).modified == ("a",)


def test_diff_rejects_duplicate_paths() -> None:
    with pytest.raises(ValueError):
        diff_indexes([rec("a"), rec("a")], [])
    with pytest.raises(ValueError):
        diff_indexes([], [rec("a"), rec("a", SHA_B)])


def test_diff_rejects_non_records() -> None:
    with pytest.raises(ValueError):
        diff_indexes([("a", SHA_A, 0o644, 6)], [])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        diff_indexes([], [None])  # type: ignore[list-item]


def test_end_to_end_rename_and_mode_from_disk(tmp_path: Path) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    write(before, "doc.txt", b"alpha\n", 0o644)
    write(before, "run.sh", b"beta\n", 0o644)
    write(after, "docs/doc.txt", b"alpha\n", 0o644)
    write(after, "run.sh", b"beta\n", 0o755)
    result = diff_indexes(build_index(before), build_index(after))
    assert result.renamed == (RenamePair("doc.txt", "docs/doc.txt", SHA_A),)
    assert result.mode_changed == ("run.sh",)
    assert result.added == () and result.removed == () and result.modified == ()


def test_build_index_empty_ignore_keeps_everything(tmp_path: Path) -> None:
    write(tmp_path, "a.pyc", b"alpha\n")
    write(tmp_path, "b.txt", b"beta\n")
    assert [r.path for r in build_index(tmp_path, ignore=[])] == ["a.pyc", "b.txt"]


def test_build_index_glob_matches_nested_paths(tmp_path: Path) -> None:
    write(tmp_path, "build/x/y.txt", b"alpha\n")
    write(tmp_path, "src/build.txt", b"beta\n")
    assert [r.path for r in build_index(tmp_path, ignore=["build/*"])] == ["src/build.txt"]


def test_diff_rename_pairs_by_digest_even_when_mode_differs() -> None:
    old = [rec("a", SHA_A, mode=0o644)]
    new = [rec("b", SHA_A, mode=0o600)]
    result = diff_indexes(old, new)
    assert result.renamed == (RenamePair("a", "b", SHA_A),)
    assert result.mode_changed == ()
    assert result.added == () and result.removed == ()
