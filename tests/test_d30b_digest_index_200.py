from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d30b_digest_index_200 import (
    DigestIndex,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    canonical_json,
    diff_indexes,
    hash_bytes,
    hash_file,
    index_fingerprint,
    mode_violations,
    parse_index,
)

H1 = "a" * 64
H2 = "b" * 64
H3 = "c" * 64


def rec(path: str, digest: str = H1, mode: int = 0o644, size: int = 1) -> FileRecord:
    return FileRecord(path, digest, mode, size)


def write(root: Path, rel: str, data: bytes = b"x", mode: int | None = None) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if mode is not None:
        os.chmod(target, mode)


# --- hashing -----------------------------------------------------------------


def test_hash_bytes_known_vector() -> None:
    assert hash_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert hash_bytes(b"") == hashlib.sha256(b"").hexdigest()
    assert hash_bytes(bytearray(b"abc")) == hash_bytes(b"abc")
    assert hash_bytes(memoryview(b"abc")) == hash_bytes(b"abc")


def test_hash_bytes_rejects_str() -> None:
    with pytest.raises(TypeError):
        hash_bytes("abc")  # type: ignore[arg-type]


def test_hash_file_matches_hash_bytes_across_chunks(tmp_path: Path) -> None:
    data = b"0123456789" * 20000  # larger than one read chunk
    target = tmp_path / "big.bin"
    target.write_bytes(data)
    assert hash_file(target) == hash_bytes(data)
    assert hash_file(str(target)) == hash_bytes(data)


def test_hash_file_empty(tmp_path: Path) -> None:
    target = tmp_path / "empty"
    target.write_bytes(b"")
    assert hash_file(target) == hash_bytes(b"")


def test_hash_file_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        hash_file(tmp_path / "missing")


# --- FileRecord validation ---------------------------------------------------


def test_file_record_valid_boundaries() -> None:
    record = FileRecord("a", H1, 0, 0)
    assert record.mode == 0
    assert FileRecord("dir/file.txt", H1, 0o7777, 10**12).size == 10**12


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "./a", "a/./b", "a/../b", "a/", "a\x00b"],
)
def test_file_record_rejects_bad_paths(path: str) -> None:
    with pytest.raises(ValueError):
        FileRecord(path, H1, 0o644, 1)


def test_file_record_rejects_non_str_path() -> None:
    with pytest.raises(TypeError):
        FileRecord(b"a", H1, 0o644, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("digest", ["", "A" * 64, "a" * 63, "a" * 65, "g" * 64, None])
def test_file_record_rejects_bad_digest(digest: object) -> None:
    with pytest.raises(ValueError):
        FileRecord("a", digest, 0o644, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", [-1, 0o10000])
def test_file_record_rejects_mode_out_of_range(mode: int) -> None:
    with pytest.raises(ValueError):
        FileRecord("a", H1, mode, 1)


@pytest.mark.parametrize("mode", [True, "644", 6.44, None])
def test_file_record_rejects_mode_wrong_type(mode: object) -> None:
    with pytest.raises(TypeError):
        FileRecord("a", H1, mode, 1)  # type: ignore[arg-type]


def test_file_record_rejects_negative_size() -> None:
    with pytest.raises(ValueError):
        FileRecord("a", H1, 0o644, -1)


def test_file_record_rejects_bool_size() -> None:
    with pytest.raises(TypeError):
        FileRecord("a", H1, 0o644, False)  # type: ignore[arg-type]


# --- DigestIndex -------------------------------------------------------------


def test_digest_index_sorts_entries_and_len() -> None:
    index = DigestIndex((rec("b"), rec("a/z"), rec("a")))
    assert [r.path for r in index.entries] == ["a", "a/z", "b"]
    assert len(index) == 3
    assert set(index.by_path()) == {"a", "a/z", "b"}


def test_digest_index_empty() -> None:
    assert len(DigestIndex()) == 0
    assert DigestIndex().entries == ()
    assert DigestIndex([]).entries == ()


def test_digest_index_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        DigestIndex((rec("a"), rec("a", H2)))


def test_digest_index_rejects_non_record() -> None:
    with pytest.raises(TypeError):
        DigestIndex(("a",))  # type: ignore[arg-type]


def test_digest_index_rejects_non_iterable() -> None:
    with pytest.raises(TypeError):
        DigestIndex(5)  # type: ignore[arg-type]


# --- build_index -------------------------------------------------------------


def test_build_index_empty_dir(tmp_path: Path) -> None:
    assert build_index(tmp_path) == DigestIndex(())


def test_build_index_records_content_mode_and_size(tmp_path: Path) -> None:
    write(tmp_path, "src/app.py", b"print(1)\n", mode=0o755)
    write(tmp_path, "README.md", b"hi", mode=0o644)
    index = build_index(tmp_path)
    by_path = index.by_path()
    assert list(by_path) == ["README.md", "src/app.py"]
    assert by_path["README.md"].digest == hash_bytes(b"hi")
    assert by_path["README.md"].size == 2
    assert by_path["src/app.py"].mode == 0o755
    assert by_path["src/app.py"].digest == hash_bytes(b"print(1)\n")


def test_build_index_is_deterministic(tmp_path: Path) -> None:
    write(tmp_path, "b/x", b"1")
    write(tmp_path, "a/y", b"2")
    write(tmp_path, "c", b"3")
    first = canonical_json(build_index(tmp_path))
    second = canonical_json(build_index(tmp_path))
    assert first == second


def test_build_index_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        build_index(tmp_path / "nope")


def test_build_index_file_root_raises(tmp_path: Path) -> None:
    write(tmp_path, "f", b"x")
    with pytest.raises(NotADirectoryError):
        build_index(tmp_path / "f")


def test_build_index_accepts_str_root(tmp_path: Path) -> None:
    write(tmp_path, "f", b"x")
    assert [r.path for r in build_index(str(tmp_path)).entries] == ["f"]


def test_build_index_ignore_file_glob(tmp_path: Path) -> None:
    write(tmp_path, "keep.py", b"1")
    write(tmp_path, "junk.pyc", b"2")
    write(tmp_path, "pkg/mod.pyc", b"3")
    index = build_index(tmp_path, ignore=["*.pyc"])
    assert [r.path for r in index.entries] == ["keep.py"]


def test_build_index_ignore_directory_prunes_subtree(tmp_path: Path) -> None:
    write(tmp_path, "build/out/a.txt", b"1")
    write(tmp_path, "build2/b.txt", b"2")
    write(tmp_path, "src/build/c.txt", b"3")
    index = build_index(tmp_path, ignore=["build"])
    assert [r.path for r in index.entries] == ["build2/b.txt", "src/build/c.txt"]


def test_build_index_ignore_nested_dir_pattern(tmp_path: Path) -> None:
    write(tmp_path, "src/build/c.txt", b"3")
    write(tmp_path, "src/keep.txt", b"4")
    index = build_index(tmp_path, ignore=["*/build"])
    assert [r.path for r in index.entries] == ["src/keep.txt"]


def test_build_index_ignore_is_case_sensitive(tmp_path: Path) -> None:
    write(tmp_path, "README.md", b"1")
    assert [r.path for r in build_index(tmp_path, ignore=["readme.md"]).entries] == ["README.md"]


def test_build_index_ignore_accepts_generator(tmp_path: Path) -> None:
    write(tmp_path, "a.log", b"1")
    write(tmp_path, "a.txt", b"2")
    index = build_index(tmp_path, ignore=(p for p in ["*.log"]))
    assert [r.path for r in index.entries] == ["a.txt"]


@pytest.mark.parametrize("bad", ["*.pyc", None, 5])
def test_build_index_rejects_bad_ignore_container(tmp_path: Path, bad: object) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore=bad)  # type: ignore[arg-type]


def test_build_index_rejects_bad_ignore_items(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        build_index(tmp_path, ignore=[1])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        build_index(tmp_path, ignore=[""])
    with pytest.raises(ValueError):
        build_index(tmp_path, ignore=["a\x00"])


def test_build_index_skips_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    write(root, "real.txt", b"1")
    write(outside, "secret.txt", b"2")
    os.symlink(outside / "secret.txt", root / "link.txt")
    os.symlink(outside, root / "linkdir")
    assert [r.path for r in build_index(root).entries] == ["real.txt"]


def test_build_index_skips_fifo_like_non_regular(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("mkfifo unavailable")
    write(tmp_path, "f.txt", b"1")
    os.mkfifo(tmp_path / "pipe")
    assert [r.path for r in build_index(tmp_path).entries] == ["f.txt"]


# --- diff_indexes ------------------------------------------------------------


def test_diff_identical_is_clean() -> None:
    index = DigestIndex((rec("a"), rec("b", H2)))
    result = diff_indexes(index, index)
    assert result == IndexDiff()
    assert result.is_clean


def test_diff_empty_indexes() -> None:
    assert diff_indexes(DigestIndex(), DigestIndex()).is_clean


def test_diff_added_and_removed() -> None:
    before = DigestIndex((rec("a", H1), rec("gone", H2)))
    after = DigestIndex((rec("a", H1), rec("new", H3)))
    result = diff_indexes(before, after)
    assert result.added == ("new",)
    assert result.removed == ("gone",)
    assert result.modified == ()
    assert result.renamed == ()
    assert not result.is_clean


def test_diff_modified_content() -> None:
    result = diff_indexes(DigestIndex((rec("a", H1),)), DigestIndex((rec("a", H2),)))
    assert result.modified == ("a",)
    assert result.added == () and result.removed == ()


def test_diff_mode_changed() -> None:
    result = diff_indexes(
        DigestIndex((rec("run.sh", mode=0o644),)),
        DigestIndex((rec("run.sh", mode=0o755),)),
    )
    assert result.mode_changed == ("run.sh",)
    assert result.modified == ()


def test_diff_modified_and_mode_changed_together() -> None:
    result = diff_indexes(
        DigestIndex((rec("a", H1, 0o644),)),
        DigestIndex((rec("a", H2, 0o600),)),
    )
    assert result.modified == ("a",)
    assert result.mode_changed == ("a",)


def test_diff_rename_pairs_identical_digest() -> None:
    before = DigestIndex((rec("old/name.txt", H1),))
    after = DigestIndex((rec("new/name.txt", H1),))
    result = diff_indexes(before, after)
    assert result.renamed == (RenamePair("old/name.txt", "new/name.txt", H1),)
    assert result.added == () and result.removed == ()


def test_diff_rename_pairing_is_deterministic_for_duplicates() -> None:
    before = DigestIndex((rec("x1", H1), rec("x2", H1)))
    after = DigestIndex((rec("y2", H1), rec("y1", H1), rec("y3", H1)))
    result = diff_indexes(before, after)
    assert result.renamed == (
        RenamePair("x1", "y1", H1),
        RenamePair("x2", "y2", H1),
    )
    assert result.added == ("y3",)
    assert result.removed == ()


def test_diff_unmatched_removal_with_rename_elsewhere() -> None:
    before = DigestIndex((rec("a", H1), rec("b", H2)))
    after = DigestIndex((rec("c", H1),))
    result = diff_indexes(before, after)
    assert result.renamed == (RenamePair("a", "c", H1),)
    assert result.removed == ("b",)
    assert result.added == ()


def test_diff_rejects_non_index() -> None:
    with pytest.raises(TypeError):
        diff_indexes(None, DigestIndex())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]


def test_diff_end_to_end_on_trees(tmp_path: Path) -> None:
    before_dir = tmp_path / "before"
    after_dir = tmp_path / "after"
    write(before_dir, "keep.txt", b"same")
    write(before_dir, "moved.txt", b"payload")
    write(before_dir, "edit.txt", b"v1")
    write(after_dir, "keep.txt", b"same")
    write(after_dir, "relocated/moved.txt", b"payload")
    write(after_dir, "edit.txt", b"v2")
    write(after_dir, "ignored.log", b"noise")
    result = diff_indexes(
        build_index(before_dir),
        build_index(after_dir, ignore=["*.log"]),
    )
    assert result.renamed == (RenamePair("moved.txt", "relocated/moved.txt", hash_bytes(b"payload")),)
    assert result.modified == ("edit.txt",)
    assert result.added == () and result.removed == ()


# --- mode_violations ---------------------------------------------------------


def test_mode_violations_default_flags_group_and_other_write() -> None:
    index = DigestIndex(
        (
            rec("ok", mode=0o644),
            rec("group_w", mode=0o664),
            rec("world_w", mode=0o666),
            rec("exec", mode=0o755),
        )
    )
    assert mode_violations(index) == ("group_w", "world_w")


def test_mode_violations_custom_bits() -> None:
    index = DigestIndex((rec("a", mode=0o600), rec("b", mode=0o644)))
    assert mode_violations(index, disallowed_bits=0o044) == ("b",)
    assert mode_violations(index, disallowed_bits=0) == ()


def test_mode_violations_empty_and_setuid() -> None:
    assert mode_violations(DigestIndex()) == ()
    index = DigestIndex((rec("suid", mode=0o4755),))
    assert mode_violations(index, disallowed_bits=0o4000) == ("suid",)


def test_mode_violations_rejects_bad_args() -> None:
    with pytest.raises(TypeError):
        mode_violations(DigestIndex(), disallowed_bits=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mode_violations(DigestIndex(), disallowed_bits=-1)
    with pytest.raises(ValueError):
        mode_violations(DigestIndex(), disallowed_bits=0o10000)
    with pytest.raises(TypeError):
        mode_violations([])  # type: ignore[arg-type]


# --- canonical JSON / fingerprint -------------------------------------------


def test_canonical_json_is_sorted_and_compact() -> None:
    index = DigestIndex((rec("b", H2, 0o600, 2), rec("a", H1, 0o644, 1)))
    text = canonical_json(index)
    assert text == (
        '{"entries":['
        f'{{"mode":420,"path":"a","sha256":"{H1}","size":1}},'
        f'{{"mode":384,"path":"b","sha256":"{H2}","size":2}}'
        '],"version":1}'
    )


def test_canonical_json_empty() -> None:
    assert canonical_json(DigestIndex()) == '{"entries":[],"version":1}'


def test_canonical_json_rejects_non_index() -> None:
    with pytest.raises(TypeError):
        canonical_json({"a": 1})  # type: ignore[arg-type]


def test_fingerprint_stable_and_sensitive() -> None:
    index = DigestIndex((rec("a", H1),))
    assert index_fingerprint(index) == index_fingerprint(DigestIndex((rec("a", H1),)))
    assert index_fingerprint(index) != index_fingerprint(DigestIndex((rec("a", H2),)))
    assert index_fingerprint(index) != index_fingerprint(DigestIndex((rec("a", H1, 0o600),)))
    assert index_fingerprint(DigestIndex()) == hash_bytes(b'{"entries":[],"version":1}')


def test_parse_index_round_trip(tmp_path: Path) -> None:
    write(tmp_path, "d/e.txt", b"data", mode=0o755)
    write(tmp_path, "top", b"")
    index = build_index(tmp_path)
    assert parse_index(canonical_json(index)) == index
    assert parse_index(canonical_json(DigestIndex())) == DigestIndex()


def test_parse_index_rejects_invalid_json() -> None:
    with pytest.raises(ValueError):
        parse_index("{not json")


def test_parse_index_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_index(b"{}")  # type: ignore[arg-type]


def test_parse_index_rejects_non_object_payload() -> None:
    with pytest.raises(TypeError):
        parse_index("[]")


def test_parse_index_rejects_bad_version() -> None:
    with pytest.raises(ValueError, match="version"):
        parse_index('{"entries":[],"version":2}')
    with pytest.raises(ValueError, match="version"):
        parse_index('{"entries":[]}')


def test_parse_index_rejects_non_list_entries() -> None:
    with pytest.raises(TypeError):
        parse_index('{"entries":{},"version":1}')
    with pytest.raises(TypeError):
        parse_index('{"version":1}')


def test_parse_index_rejects_malformed_record() -> None:
    with pytest.raises(TypeError):
        parse_index('{"entries":["x"],"version":1}')
    with pytest.raises(ValueError, match="missing"):
        parse_index('{"entries":[{"path":"a"}],"version":1}')
    bad_digest = '{"entries":[{"path":"a","sha256":"zz","mode":420,"size":1}],"version":1}'
    with pytest.raises(ValueError):
        parse_index(bad_digest)
    bad_path = f'{{"entries":[{{"path":"../a","sha256":"{H1}","mode":420,"size":1}}],"version":1}}'
    with pytest.raises(ValueError):
        parse_index(bad_path)


def test_parse_index_rejects_duplicate_paths() -> None:
    text = (
        f'{{"entries":[{{"path":"a","sha256":"{H1}","mode":420,"size":1}},'
        f'{{"path":"a","sha256":"{H2}","mode":420,"size":1}}],"version":1}}'
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_index(text)
