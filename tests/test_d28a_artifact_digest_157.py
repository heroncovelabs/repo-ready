from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from repo_ready.d28a_artifact_digest_157 import (
    ArtifactDigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    parse_manifest,
    render_manifest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, rel: str, data: bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported on this platform")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    _write(tmp_path, "b.txt", b"bee")
    _write(tmp_path, "a.txt", b"ay")
    _write(tmp_path, "sub/z.bin", b"\x00\x01")
    _write(tmp_path, "sub/deeper/empty", b"")
    return tmp_path


def test_digest_tree_lists_sorted_files_with_sizes_and_hashes(tree: Path) -> None:
    result = digest_tree(tree)
    assert result.files == (
        FileDigest("a.txt", 2, _sha(b"ay")),
        FileDigest("b.txt", 3, _sha(b"bee")),
        FileDigest("sub/deeper/empty", 0, EMPTY_SHA256),
        FileDigest("sub/z.bin", 2, _sha(b"\x00\x01")),
    )
    expected_root = _sha(
        "".join(f"{entry.sha256}  {entry.path}\n" for entry in result.files).encode()
    )
    assert result.root_sha256 == expected_root


def test_digest_tree_is_deterministic_across_creation_order(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    _write(first, "x/1", b"1")
    _write(first, "y", b"2")
    _write(second, "y", b"2")
    _write(second, "x/1", b"1")
    assert digest_tree(first) == digest_tree(second)
    assert digest_tree(str(first)) == digest_tree(first)


def test_empty_directory_digest(tmp_path: Path) -> None:
    result = digest_tree(tmp_path)
    assert result == TreeDigest(root_sha256=EMPTY_SHA256, files=())


def test_root_digest_changes_on_content_and_rename(tmp_path: Path) -> None:
    _write(tmp_path, "f", b"data")
    original = digest_tree(tmp_path).root_sha256
    _write(tmp_path, "f", b"Data")
    modified = digest_tree(tmp_path).root_sha256
    (tmp_path / "f").rename(tmp_path / "g")
    renamed = digest_tree(tmp_path).root_sha256
    assert len({original, modified, renamed}) == 3


def test_large_file_is_hashed_across_chunks(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1024 + b"tail"
    _write(tmp_path, "big", data)
    (entry,) = digest_tree(tmp_path).files
    assert entry == FileDigest("big", len(data), _sha(data))


def test_ignore_patterns_match_names_and_paths_and_prune_dirs(tree: Path) -> None:
    _write(tree, ".git/HEAD", b"ref")
    _write(tree, "sub/skip.log", b"log")
    result = digest_tree(tree, ignore=[".git", "*.log", "sub/deeper"])
    assert [entry.path for entry in result.files] == ["a.txt", "b.txt", "sub/z.bin"]


def test_ignore_patterns_are_case_sensitive(tmp_path: Path) -> None:
    _write(tmp_path, "README.MD", b"x")
    result = digest_tree(tmp_path, ignore=("*.md",))
    assert [entry.path for entry in result.files] == ["README.MD"]


def test_ignoring_everything_gives_empty_digest(tree: Path) -> None:
    assert digest_tree(tree, ignore=["*"]) == TreeDigest(EMPTY_SHA256, ())


def test_symlinked_file_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "real", b"x")
    _symlink(tmp_path / "real", tmp_path / "link")
    with pytest.raises(ArtifactDigestError, match="symlinks are not supported: link"):
        digest_tree(tmp_path)


def test_symlinked_directory_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "real/f", b"x")
    (tmp_path / "sub").mkdir()
    _symlink(tmp_path / "real", tmp_path / "sub" / "alias")
    with pytest.raises(ArtifactDigestError, match="sub/alias"):
        digest_tree(tmp_path)


def test_ignored_symlink_is_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "real", b"x")
    _symlink(tmp_path / "real", tmp_path / "link")
    assert [entry.path for entry in digest_tree(tmp_path, ignore=["link"]).files] == ["real"]


def test_symlinked_root_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    _symlink(tmp_path / "real", tmp_path / "alias")
    with pytest.raises(ArtifactDigestError, match="root must not be a symlink"):
        digest_tree(tmp_path / "alias")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
def test_special_files_are_rejected(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ArtifactDigestError, match="unsupported file type: pipe"):
        digest_tree(tmp_path)


def test_missing_root_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ArtifactDigestError, match="root is not a directory"):
        digest_tree(tmp_path / "missing")


def test_file_root_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "f", b"x")
    with pytest.raises(ArtifactDigestError, match="root is not a directory"):
        digest_tree(tmp_path / "f")


@pytest.mark.parametrize("root", [None, 42, b"/tmp"])
def test_non_path_root_is_rejected(root: object) -> None:
    with pytest.raises(ArtifactDigestError, match="root must be a path"):
        digest_tree(root)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ignore", "message"),
    [
        ("*.log", "not a str"),
        (5, "iterable of patterns, got int"),
        ([3], "pattern must be a str, got int"),
        ([""], "must not be empty"),
        (["  "], "must not be empty"),
        (["/abs"], "must be relative"),
    ],
)
def test_invalid_ignore_patterns_are_rejected(tmp_path: Path, ignore: object, message: str) -> None:
    with pytest.raises(ArtifactDigestError, match=message):
        digest_tree(tmp_path, ignore=ignore)  # type: ignore[arg-type]


def test_render_manifest_is_canonical_json(tree: Path) -> None:
    result = digest_tree(tree)
    text = render_manifest(result)
    assert text.endswith("\n")
    document = json.loads(text)
    assert list(document) == ["files", "root_sha256", "version"]
    assert document["version"] == 1
    assert document["root_sha256"] == result.root_sha256
    assert document["files"][0] == {"path": "a.txt", "sha256": _sha(b"ay"), "size": 2}
    assert render_manifest(digest_tree(tree)) == text


def test_render_manifest_rejects_non_tree() -> None:
    with pytest.raises(ArtifactDigestError, match="tree must be a TreeDigest, got dict"):
        render_manifest({})  # type: ignore[arg-type]


def test_manifest_round_trip(tree: Path) -> None:
    result = digest_tree(tree)
    assert parse_manifest(render_manifest(result)) == result


def test_empty_manifest_round_trip(tmp_path: Path) -> None:
    result = digest_tree(tmp_path)
    assert parse_manifest(render_manifest(result)) == result


def _manifest(**overrides: object) -> str:
    record = {"path": "a", "size": 1, "sha256": "0" * 64}
    files = overrides.pop("files", [record])
    valid = [r for r in files if isinstance(r, dict) and "path" in r and "sha256" in r]
    combined = "".join(f"{r['sha256']}  {r['path']}\n" for r in valid)
    document = {"version": 1, "root_sha256": _sha(combined.encode()), "files": files}
    document.update(overrides)
    return json.dumps(document)


def test_parse_manifest_accepts_valid_document() -> None:
    parsed = parse_manifest(_manifest())
    assert parsed.files == (FileDigest("a", 1, "0" * 64),)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "must be a JSON object"),
        (json.dumps({"version": 1, "files": []}), "exactly the keys"),
        (_manifest(extra=1), "exactly the keys"),
        (_manifest(version=2), "unsupported manifest version: 2"),
        (_manifest(version=True), "unsupported manifest version: True"),
        (_manifest(files={}), "'files' must be a list"),
        (_manifest(files=["a"]), "record 0 must be an object"),
        (_manifest(files=[{"path": "a", "size": 1}]), "record 0 must be an object"),
        (_manifest(files=[{"path": "", "size": 1, "sha256": "0" * 64}]), "invalid path"),
        (_manifest(files=[{"path": 7, "size": 1, "sha256": "0" * 64}]), "invalid path"),
        (_manifest(files=[{"path": "/a", "size": 1, "sha256": "0" * 64}]), "normalised relative"),
        (_manifest(files=[{"path": "a/../b", "size": 1, "sha256": "0" * 64}]), "normalised relative"),
        (_manifest(files=[{"path": "a//b", "size": 1, "sha256": "0" * 64}]), "normalised relative"),
        (_manifest(files=[{"path": "a", "size": -1, "sha256": "0" * 64}]), "non-negative integer"),
        (_manifest(files=[{"path": "a", "size": 1.5, "sha256": "0" * 64}]), "non-negative integer"),
        (_manifest(files=[{"path": "a", "size": True, "sha256": "0" * 64}]), "non-negative integer"),
        (_manifest(files=[{"path": "a", "size": 1, "sha256": "A" * 64}]), "64 lowercase hex"),
        (_manifest(files=[{"path": "a", "size": 1, "sha256": "0" * 63}]), "64 lowercase hex"),
        (
            _manifest(
                files=[
                    {"path": "b", "size": 1, "sha256": "0" * 64},
                    {"path": "a", "size": 1, "sha256": "0" * 64},
                ]
            ),
            "unique and sorted",
        ),
        (
            _manifest(
                files=[
                    {"path": "a", "size": 1, "sha256": "0" * 64},
                    {"path": "a", "size": 1, "sha256": "0" * 64},
                ]
            ),
            "unique and sorted",
        ),
        (_manifest(root_sha256="f" * 64), "root_sha256 does not match"),
    ],
)
def test_parse_manifest_rejects_malformed_documents(text: str, message: str) -> None:
    with pytest.raises(ArtifactDigestError, match=message):
        parse_manifest(text)


def test_parse_manifest_rejects_non_str() -> None:
    with pytest.raises(ArtifactDigestError, match="manifest must be a str, got bytes"):
        parse_manifest(b"{}")  # type: ignore[arg-type]
