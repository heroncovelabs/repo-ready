from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from repo_ready.d28a_artifact_digest_137 import (
    DigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    manifest_json,
    parse_manifest,
)

EMPTY_LIST_DIGEST = hashlib.sha256(b"[]").hexdigest()


def _write(root: Path, rel: str, data: bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _sample_tree(root: Path) -> None:
    _write(root, "b.txt", b"bravo")
    _write(root, "a.txt", b"alpha")
    _write(root, "sub/deep/c.bin", b"\x00\x01\x02")
    _write(root, "sub/empty.txt", b"")


def test_digest_tree_hashes_files_sorted_by_path(tmp_path: Path) -> None:
    _sample_tree(tmp_path)
    tree = digest_tree(tmp_path)
    assert [entry.path for entry in tree.files] == [
        "a.txt",
        "b.txt",
        "sub/deep/c.bin",
        "sub/empty.txt",
    ]
    assert tree.files[0] == FileDigest("a.txt", 5, hashlib.sha256(b"alpha").hexdigest())
    assert tree.files[3] == FileDigest("sub/empty.txt", 0, hashlib.sha256(b"").hexdigest())
    assert tree.total_size == 13


def test_root_digest_is_hash_of_canonical_records(tmp_path: Path) -> None:
    _write(tmp_path, "x", b"x")
    tree = digest_tree(tmp_path)
    canonical = json.dumps(
        [{"path": "x", "sha256": hashlib.sha256(b"x").hexdigest(), "size": 1}],
        separators=(",", ":"),
    )
    assert tree.root_digest == hashlib.sha256(canonical.encode()).hexdigest()


def test_identical_trees_share_digest_regardless_of_creation_order(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    _write(first, "a", b"1")
    _write(first, "z/b", b"2")
    _write(second, "z/b", b"2")
    _write(second, "a", b"1")
    os.utime(second / "a", (0, 0))
    assert digest_tree(first) == digest_tree(second)


def test_content_change_changes_root_digest(tmp_path: Path) -> None:
    _write(tmp_path, "a", b"1")
    before = digest_tree(tmp_path).root_digest
    _write(tmp_path, "a", b"2")
    assert digest_tree(tmp_path).root_digest != before


def test_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "only_dirs" / "nested").mkdir(parents=True)
    tree = digest_tree(tmp_path)
    assert tree.files == ()
    assert tree.total_size == 0
    assert tree.root_digest == EMPTY_LIST_DIGEST


def test_accepts_str_root(tmp_path: Path) -> None:
    _write(tmp_path, "a", b"1")
    assert digest_tree(str(tmp_path)) == digest_tree(tmp_path)


def test_large_file_spanning_multiple_chunks(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1024
    _write(tmp_path, "big.bin", data)
    (entry,) = digest_tree(tmp_path).files
    assert entry.size == len(data)
    assert entry.sha256 == hashlib.sha256(data).hexdigest()


def test_ignore_matches_basename_and_prunes_directories(tmp_path: Path) -> None:
    _sample_tree(tmp_path)
    _write(tmp_path, "__pycache__/mod.pyc", b"junk")
    _write(tmp_path, "sub/__pycache__/x.pyc", b"junk")
    tree = digest_tree(tmp_path, ignore=["__pycache__", "*.bin"])
    assert [entry.path for entry in tree.files] == ["a.txt", "b.txt", "sub/empty.txt"]


def test_ignore_matches_full_relative_path(tmp_path: Path) -> None:
    _sample_tree(tmp_path)
    tree = digest_tree(tmp_path, ignore=("sub/deep",))
    assert [entry.path for entry in tree.files] == ["a.txt", "b.txt", "sub/empty.txt"]


def test_ignore_is_case_sensitive(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", b"r")
    tree = digest_tree(tmp_path, ignore=["readme.md"])
    assert [entry.path for entry in tree.files] == ["README.md"]


def test_ignore_accepts_generator(tmp_path: Path) -> None:
    _sample_tree(tmp_path)
    tree = digest_tree(tmp_path, ignore=(p for p in ["*.txt"]))
    assert [entry.path for entry in tree.files] == ["sub/deep/c.bin"]


def test_rejects_file_symlink(tmp_path: Path) -> None:
    _write(tmp_path, "real", b"r")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(DigestError, match="symlinks are not supported: link"):
        digest_tree(tmp_path)


def test_rejects_directory_symlink(tmp_path: Path) -> None:
    target = tmp_path / "outside"
    _write(target, "f", b"f")
    root = tmp_path / "root"
    root.mkdir()
    (root / "sub").mkdir()
    (root / "sub" / "dirlink").symlink_to(target, target_is_directory=True)
    with pytest.raises(DigestError, match="sub/dirlink"):
        digest_tree(root)


def test_rejects_dangling_symlink(tmp_path: Path) -> None:
    (tmp_path / "dangling").symlink_to(tmp_path / "missing")
    with pytest.raises(DigestError, match="symlinks are not supported"):
        digest_tree(tmp_path)


def test_ignored_symlink_is_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "real", b"r")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    tree = digest_tree(tmp_path, ignore=["link"])
    assert [entry.path for entry in tree.files] == ["real"]


def test_rejects_symlink_root(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(DigestError, match="root is a symlink"):
        digest_tree(link)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires mkfifo")
def test_rejects_special_files(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(DigestError, match="unsupported file type: pipe"):
        digest_tree(tmp_path)


def test_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(DigestError, match="root is not a directory"):
        digest_tree(tmp_path / "missing")


def test_rejects_file_root(tmp_path: Path) -> None:
    _write(tmp_path, "file", b"f")
    with pytest.raises(DigestError, match="root is not a directory"):
        digest_tree(tmp_path / "file")


@pytest.mark.parametrize("root", [None, 3, b"/tmp"])
def test_rejects_non_path_root(root: object) -> None:
    with pytest.raises(DigestError, match="root must be a str or path"):
        digest_tree(root)  # type: ignore[arg-type]


def test_rejects_empty_root() -> None:
    with pytest.raises(DigestError, match="root must not be empty"):
        digest_tree("")


@pytest.mark.parametrize("ignore", ["*.txt", b"*.txt", 5, None])
def test_rejects_non_iterable_or_string_ignore(tmp_path: Path, ignore: object) -> None:
    with pytest.raises(DigestError, match="ignore must be an iterable"):
        digest_tree(tmp_path, ignore=ignore)  # type: ignore[arg-type]


def test_rejects_non_string_pattern(tmp_path: Path) -> None:
    with pytest.raises(DigestError, match="ignore pattern must be a str, got int"):
        digest_tree(tmp_path, ignore=["ok", 1])  # type: ignore[list-item]


def test_rejects_empty_pattern(tmp_path: Path) -> None:
    with pytest.raises(DigestError, match="ignore pattern must not be empty"):
        digest_tree(tmp_path, ignore=[""])


def test_manifest_json_is_stable_and_round_trips(tmp_path: Path) -> None:
    _sample_tree(tmp_path)
    tree = digest_tree(tmp_path)
    text = manifest_json(tree)
    assert text.endswith("\n")
    assert text == manifest_json(digest_tree(tmp_path))
    data = json.loads(text)
    assert list(data) == ["files", "root_digest", "version"]
    assert data["version"] == 1
    assert data["root_digest"] == tree.root_digest
    assert parse_manifest(text) == tree


def test_manifest_round_trips_empty_tree(tmp_path: Path) -> None:
    tree = digest_tree(tmp_path)
    assert parse_manifest(manifest_json(tree)) == tree


def test_manifest_json_rejects_non_tree() -> None:
    with pytest.raises(DigestError, match="tree must be a TreeDigest, got dict"):
        manifest_json({})  # type: ignore[arg-type]


def test_parse_manifest_sorts_unordered_records() -> None:
    a, b = FileDigest("a", 2, "a" * 64), FileDigest("b", 1, "b" * 64)
    canonical = json.dumps([a.to_dict(), b.to_dict()], sort_keys=True, separators=(",", ":"))
    text = json.dumps(
        {
            "version": 1,
            "root_digest": hashlib.sha256(canonical.encode()).hexdigest(),
            "files": [b.to_dict(), a.to_dict()],
        }
    )
    tree = parse_manifest(text)
    assert isinstance(tree, TreeDigest)
    assert tree.files == (a, b)


def _manifest(files: list[object], **overrides: object) -> str:
    data: dict[str, object] = {"version": 1, "root_digest": EMPTY_LIST_DIGEST, "files": files}
    data.update(overrides)
    return json.dumps(data)


GOOD_RECORD = {"path": "a", "size": 1, "sha256": "0" * 64}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "must be a JSON object"),
        (json.dumps({"version": 1, "files": []}), "keys must be exactly"),
        (_manifest([], version=2), "unsupported manifest version: 2"),
        (_manifest([], version=True), "unsupported manifest version: True"),
        (_manifest([], version=1.0), "unsupported manifest version: 1.0"),
        (_manifest({}), "'files' must be a list"),  # type: ignore[arg-type]
        (_manifest(["x"]), r"files\[0\] must be a JSON object"),
        (_manifest([{"path": "a", "size": 1}]), r"files\[0\] keys must be exactly"),
        (_manifest([{**GOOD_RECORD, "path": "/abs"}]), r"files\[0\]\.path"),
        (_manifest([{**GOOD_RECORD, "path": "../up"}]), r"files\[0\]\.path"),
        (_manifest([{**GOOD_RECORD, "path": "a//b"}]), r"files\[0\]\.path"),
        (_manifest([{**GOOD_RECORD, "path": "a\\b"}]), r"files\[0\]\.path"),
        (_manifest([{**GOOD_RECORD, "path": ""}]), r"files\[0\]\.path"),
        (_manifest([{**GOOD_RECORD, "path": 7}]), r"files\[0\]\.path"),
        (_manifest([{**GOOD_RECORD, "size": -1}]), r"files\[0\]\.size"),
        (_manifest([{**GOOD_RECORD, "size": 1.5}]), r"files\[0\]\.size"),
        (_manifest([{**GOOD_RECORD, "size": True}]), r"files\[0\]\.size"),
        (_manifest([{**GOOD_RECORD, "sha256": "A" * 64}]), r"files\[0\]\.sha256"),
        (_manifest([{**GOOD_RECORD, "sha256": "0" * 63}]), r"files\[0\]\.sha256"),
        (_manifest([GOOD_RECORD, {**GOOD_RECORD, "sha256": None}]), r"files\[1\]\.sha256"),
        (_manifest([GOOD_RECORD, GOOD_RECORD]), "duplicate file paths"),
        (_manifest([GOOD_RECORD]), "root_digest does not match"),
    ],
)
def test_parse_manifest_rejects_malformed_input(text: str, message: str) -> None:
    with pytest.raises(DigestError, match=message):
        parse_manifest(text)


def test_parse_manifest_rejects_non_string() -> None:
    with pytest.raises(DigestError, match="manifest must be a str, got bytes"):
        parse_manifest(b"{}")  # type: ignore[arg-type]


def test_digest_tree_has_no_side_effects(tmp_path: Path) -> None:
    _sample_tree(tmp_path)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    manifest_json(digest_tree(tmp_path))
    after = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert before == after
