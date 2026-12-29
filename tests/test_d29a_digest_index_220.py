from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d29a_digest_index_220 import (
    DigestIndex,
    FileEntry,
    IndexDiff,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    entry_from_record,
    index_digest,
    index_from_records,
    validate_relpath,
)

H1 = "a" * 64
H2 = "b" * 64
H3 = "c" * 64


def _e(path: str, sha: str = H1, mode: int = 0o644, size: int = 1) -> FileEntry:
    return FileEntry(path=path, sha256=sha, mode=mode, size=size)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- FileEntry validation -------------------------------------------------

def test_file_entry_happy_path() -> None:
    e = _e("src/a.py", H2, 0o755, 10)
    assert (e.path, e.sha256, e.mode, e.size) == ("src/a.py", H2, 0o755, 10)


@pytest.mark.parametrize("path", ["", "/abs", "a//b", "a/./b", "a/../b", "a\\b", "a\x00b", "a/"])
def test_file_entry_rejects_bad_paths(path: str) -> None:
    with pytest.raises(ValueError):
        _e(path)


def test_file_entry_rejects_non_str_path() -> None:
    with pytest.raises(TypeError):
        FileEntry(path=3, sha256=H1, mode=0o644, size=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("sha", ["", "A" * 64, "a" * 63, "a" * 65, "g" * 64])
def test_file_entry_rejects_bad_sha(sha: str) -> None:
    with pytest.raises(ValueError):
        _e("x", sha)


def test_file_entry_rejects_non_str_sha() -> None:
    with pytest.raises(ValueError):
        FileEntry(path="x", sha256=None, mode=0o644, size=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o1000, 0o7777])
def test_file_entry_mode_range(mode: int) -> None:
    with pytest.raises(ValueError):
        _e("x", mode=mode)


def test_file_entry_mode_boundaries_and_types() -> None:
    assert _e("x", mode=0).mode == 0
    assert _e("x", mode=0o777).mode == 0o777
    with pytest.raises(TypeError):
        _e("x", mode=True)
    with pytest.raises(TypeError):
        _e("x", mode="644")  # type: ignore[arg-type]


def test_file_entry_size_boundaries() -> None:
    assert _e("x", size=0).size == 0
    with pytest.raises(ValueError):
        _e("x", size=-1)
    with pytest.raises(TypeError):
        FileEntry(path="x", sha256=H1, mode=0o644, size=1.0)  # type: ignore[arg-type]


def test_validate_relpath_returns_path() -> None:
    assert validate_relpath("a/b.txt") == "a/b.txt"
    with pytest.raises(TypeError):
        validate_relpath(None)


# --- DigestIndex -----------------------------------------------------------

def test_index_sorts_entries_by_path() -> None:
    idx = DigestIndex((_e("b"), _e("a/z"), _e("a")))
    assert idx.paths() == ("a", "a/z", "b")


def test_index_empty_and_default() -> None:
    assert DigestIndex().entries == ()
    assert DigestIndex(()).paths() == ()


def test_index_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        DigestIndex((_e("a"), _e("a", H2)))


def test_index_rejects_non_entries() -> None:
    with pytest.raises(TypeError):
        DigestIndex(({"path": "a"},))  # type: ignore[arg-type]


def test_index_get() -> None:
    idx = DigestIndex((_e("a"), _e("b", H2)))
    assert idx.get("b") == _e("b", H2)
    assert idx.get("missing") is None


# --- build_index -----------------------------------------------------------

def test_build_index_hashes_files(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_bytes(b"print(1)\n")
    (tmp_path / "README.md").write_bytes(b"")
    idx = build_index(tmp_path)
    assert idx.paths() == ("README.md", "pkg/m.py")
    readme = idx.get("README.md")
    assert readme is not None and readme.sha256 == _sha(b"") and readme.size == 0
    m = idx.get("pkg/m.py")
    assert m is not None and m.sha256 == _sha(b"print(1)\n") and m.size == 9


def test_build_index_accepts_str_root(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"x")
    assert build_index(str(tmp_path)).paths() == ("f",)


def test_build_index_empty_directory(tmp_path: Path) -> None:
    assert build_index(tmp_path) == DigestIndex(())


def test_build_index_ignore_basename_and_path_globs(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_bytes(b"k")
    (tmp_path / "drop.log").write_bytes(b"d")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.log").write_bytes(b"x")
    (tmp_path / "sub" / "y.txt").write_bytes(b"y")
    idx = build_index(tmp_path, ignore=["*.log"])
    assert idx.paths() == ("keep.txt", "sub/y.txt")
    idx2 = build_index(tmp_path, ignore=["sub/*.txt"])
    assert idx2.paths() == ("drop.log", "keep.txt", "sub/x.log")


def test_build_index_ignore_directory_prunes_subtree(tmp_path: Path) -> None:
    (tmp_path / "cache" / "deep").mkdir(parents=True)
    (tmp_path / "cache" / "deep" / "f").write_bytes(b"f")
    (tmp_path / "top").write_bytes(b"t")
    assert build_index(tmp_path, ignore=["cache"]).paths() == ("top",)
    assert build_index(tmp_path, ignore=["deep"]).paths() == ("top",)


def test_build_index_ignore_accepts_generator_and_tuple(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"a")
    (tmp_path / "b.md").write_bytes(b"b")
    assert build_index(tmp_path, ignore=(p for p in ["*.md"])).paths() == ("a.py",)
    assert build_index(tmp_path, ignore=("*.py", "*.md")).paths() == ()


def test_build_index_rejects_bare_string_ignore(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore="*.log")


@pytest.mark.parametrize("bad", [[1], [None], [b"*.py"]])
def test_build_index_rejects_non_str_patterns(tmp_path: Path, bad: list) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore=bad)


@pytest.mark.parametrize("bad", [[""], ["   "]])
def test_build_index_rejects_empty_patterns(tmp_path: Path, bad: list) -> None:
    with pytest.raises(ValueError):
        build_index(tmp_path, ignore=bad)


def test_build_index_missing_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_index(tmp_path / "nope")


def test_build_index_root_is_file(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_bytes(b"x")
    with pytest.raises(NotADirectoryError):
        build_index(f)


def test_build_index_rejects_bad_root_type() -> None:
    with pytest.raises(TypeError):
        build_index(42)  # type: ignore[arg-type]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    (tmp_path / "real").write_bytes(b"r")
    try:
        os.symlink(tmp_path / "real", tmp_path / "link")
    except OSError:
        pytest.skip("cannot create symlink")
    assert build_index(tmp_path).paths() == ("real",)


@pytest.mark.skipif(os.name != "posix", reason="posix permission bits")
def test_build_index_records_mode(tmp_path: Path) -> None:
    f = tmp_path / "run.sh"
    f.write_bytes(b"#!/bin/sh\n")
    os.chmod(f, 0o755)
    assert build_index(tmp_path).get("run.sh").mode == 0o755  # type: ignore[union-attr]


# --- records ---------------------------------------------------------------

def test_entry_from_record_happy_path() -> None:
    rec = {"path": "a", "sha256": H1, "mode": 0o600, "size": 3, "extra": "ignored"}
    assert entry_from_record(rec) == FileEntry("a", H1, 0o600, 3)


def test_entry_from_record_errors() -> None:
    with pytest.raises(TypeError):
        entry_from_record(["a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing keys"):
        entry_from_record({"path": "a", "sha256": H1})
    with pytest.raises(ValueError):
        entry_from_record({"path": "../a", "sha256": H1, "mode": 0o644, "size": 1})


def test_index_from_records_sorts_and_handles_empty() -> None:
    idx = index_from_records(
        [
            {"path": "b", "sha256": H1, "mode": 0o644, "size": 1},
            {"path": "a", "sha256": H2, "mode": 0o644, "size": 2},
        ]
    )
    assert idx.paths() == ("a", "b")
    assert index_from_records([]) == DigestIndex(())


def test_index_from_records_rejects_bad_inputs() -> None:
    with pytest.raises(TypeError):
        index_from_records("abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        index_from_records({"path": "a"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate"):
        index_from_records(
            [
                {"path": "a", "sha256": H1, "mode": 0o644, "size": 1},
                {"path": "a", "sha256": H1, "mode": 0o644, "size": 1},
            ]
        )


# --- digest ----------------------------------------------------------------

def test_index_digest_is_canonical_and_order_independent() -> None:
    a = DigestIndex((_e("a"), _e("b", H2)))
    b = DigestIndex((_e("b", H2), _e("a")))
    assert index_digest(a) == index_digest(b)
    assert len(index_digest(a)) == 64


def test_index_digest_empty_matches_sha256_of_empty_text() -> None:
    assert index_digest(DigestIndex()) == hashlib.sha256(b"").hexdigest()


def test_index_digest_changes_with_content_mode_size_path() -> None:
    base = index_digest(DigestIndex((_e("a"),)))
    assert index_digest(DigestIndex((_e("a", H2),))) != base
    assert index_digest(DigestIndex((_e("a", mode=0o755),))) != base
    assert index_digest(DigestIndex((_e("a", size=2),))) != base
    assert index_digest(DigestIndex((_e("c"),))) != base


def test_index_digest_rejects_non_index() -> None:
    with pytest.raises(TypeError):
        index_digest([_e("a")])  # type: ignore[arg-type]


# --- diff ------------------------------------------------------------------

def test_diff_identical_is_empty() -> None:
    idx = DigestIndex((_e("a"), _e("b")))
    d = diff_indexes(idx, idx)
    assert d.is_empty
    assert d == IndexDiff((), (), (), (), ())


def test_diff_empty_indexes() -> None:
    assert diff_indexes(DigestIndex(), DigestIndex()).is_empty


def test_diff_added_and_removed_sorted() -> None:
    old = DigestIndex((_e("z", H1), _e("m", H2)))
    new = DigestIndex((_e("c", H3),))
    d = diff_indexes(old, new, detect_renames=False)
    assert d.added == ("c",)
    assert d.removed == ("m", "z")
    assert d.modified == () and d.renamed == ()


def test_diff_modified_content() -> None:
    d = diff_indexes(DigestIndex((_e("a", H1),)), DigestIndex((_e("a", H2),)))
    assert d.modified == ("a",)
    assert d.added == () and d.removed == ()
    assert not d.is_empty


def test_diff_mode_change_reported_separately() -> None:
    d = diff_indexes(DigestIndex((_e("run", mode=0o644),)), DigestIndex((_e("run", mode=0o755),)))
    assert d.mode_changed == (ModeChange("run", 0o644, 0o755),)
    assert d.modified == ()


def test_diff_content_and_mode_change_both_reported() -> None:
    d = diff_indexes(DigestIndex((_e("a", H1, 0o644),)), DigestIndex((_e("a", H2, 0o600),)))
    assert d.modified == ("a",)
    assert d.mode_changed == (ModeChange("a", 0o644, 0o600),)


def test_diff_detects_simple_rename() -> None:
    d = diff_indexes(DigestIndex((_e("old.py", H1),)), DigestIndex((_e("new.py", H1),)))
    assert d.renamed == (Rename("old.py", "new.py", H1, 0o644),)
    assert d.added == () and d.removed == ()


def test_diff_rename_disabled() -> None:
    d = diff_indexes(
        DigestIndex((_e("old.py", H1),)),
        DigestIndex((_e("new.py", H1),)),
        detect_renames=False,
    )
    assert d.renamed == ()
    assert d.added == ("new.py",) and d.removed == ("old.py",)


def test_diff_rename_requires_same_mode() -> None:
    d = diff_indexes(
        DigestIndex((_e("old", H1, 0o644),)),
        DigestIndex((_e("new", H1, 0o755),)),
    )
    assert d.renamed == ()
    assert d.added == ("new",) and d.removed == ("old",)


def test_diff_rename_pairs_duplicates_in_sorted_order() -> None:
    old = DigestIndex((_e("x1", H1), _e("x2", H1), _e("x3", H1)))
    new = DigestIndex((_e("y2", H1), _e("y1", H1)))
    d = diff_indexes(old, new)
    assert d.renamed == (Rename("x1", "y1", H1, 0o644), Rename("x2", "y2", H1, 0o644))
    assert d.removed == ("x3",)
    assert d.added == ()


def test_diff_rename_does_not_absorb_modified_or_common_files() -> None:
    old = DigestIndex((_e("keep", H1), _e("gone", H2)))
    new = DigestIndex((_e("keep", H3), _e("moved", H2)))
    d = diff_indexes(old, new)
    assert d.modified == ("keep",)
    assert d.renamed == (Rename("gone", "moved", H2, 0o644),)
    assert d.added == () and d.removed == ()


def test_diff_rename_output_is_sorted() -> None:
    old = DigestIndex((_e("b", H2), _e("a", H1)))
    new = DigestIndex((_e("d", H2), _e("c", H1)))
    d = diff_indexes(old, new)
    assert [r.old_path for r in d.renamed] == ["a", "b"]


def test_diff_rejects_bad_types() -> None:
    with pytest.raises(TypeError):
        diff_indexes([], DigestIndex())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        diff_indexes(DigestIndex(), DigestIndex(), detect_renames=1)  # type: ignore[arg-type]


def test_end_to_end_build_and_diff(tmp_path: Path) -> None:
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    for d in (old_dir, new_dir):
        d.mkdir()
    (old_dir / "a.txt").write_bytes(b"same")
    (old_dir / "b.txt").write_bytes(b"moved")
    (old_dir / "c.txt").write_bytes(b"v1")
    (old_dir / "noise.log").write_bytes(b"x")
    (new_dir / "a.txt").write_bytes(b"same")
    (new_dir / "renamed.txt").write_bytes(b"moved")
    (new_dir / "c.txt").write_bytes(b"v2")
    (new_dir / "noise.log").write_bytes(b"y")
    d = diff_indexes(build_index(old_dir, ["*.log"]), build_index(new_dir, ["*.log"]))
    assert [(r.old_path, r.new_path, r.sha256) for r in d.renamed] == [("b.txt", "renamed.txt", _sha(b"moved"))]
    assert d.modified == ("c.txt",)
    assert d.added == () and d.removed == ()
