import hashlib
import json
import os
from pathlib import Path

import pytest

from repo_ready.d28a_artifact_digest_177 import (
    DigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    manifest_from_json,
    manifest_to_json,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tree(root: Path, files: dict[str, bytes]) -> Path:
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _paths(tree: TreeDigest) -> list[str]:
    return [entry.path for entry in tree.files]


def test_empty_directory_has_no_files_and_stable_digest(tmp_path):
    tree = digest_tree(tmp_path)

    assert tree.files == ()
    assert tree.total_size == 0
    assert tree.root_digest == EMPTY_SHA256


def test_files_are_hashed_and_sorted_by_relative_posix_path(tmp_path):
    _make_tree(tmp_path, {"b.txt": b"bee", "a/z.txt": b"zed", "a/b/c.txt": b"", "A.txt": b"up"})

    tree = digest_tree(tmp_path)

    assert _paths(tree) == ["A.txt", "a/b/c.txt", "a/z.txt", "b.txt"]
    assert tree.files[1] == FileDigest(path="a/b/c.txt", size=0, sha256=EMPTY_SHA256)
    assert tree.files[3] == FileDigest(path="b.txt", size=3, sha256=_sha(b"bee"))
    assert tree.total_size == 8


def test_large_file_spanning_multiple_chunks(tmp_path):
    data = bytes(range(256)) * 1024 + b"tail"
    _make_tree(tmp_path, {"big.bin": data})

    (entry,) = digest_tree(tmp_path).files

    assert entry.size == len(data)
    assert entry.sha256 == _sha(data)


def test_root_digest_is_deterministic_across_identical_trees(tmp_path):
    files = {"x/1.txt": b"one", "x/2.txt": b"two", "top": b"t"}
    first = digest_tree(_make_tree(tmp_path / "first", files))
    second = digest_tree(_make_tree(tmp_path / "second", dict(reversed(files.items()))))

    assert first == second


def test_accepts_str_root(tmp_path):
    _make_tree(tmp_path, {"f": b"data"})

    assert digest_tree(str(tmp_path)) == digest_tree(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        lambda root: (root / "a.txt").write_bytes(b"changed"),
        lambda root: (root / "a.txt").rename(root / "renamed.txt"),
        lambda root: (root / "new.txt").write_bytes(b""),
        lambda root: (root / "sub" / "b.txt").unlink(),
    ],
    ids=["content", "rename", "added-empty-file", "removed"],
)
def test_root_digest_changes_with_tree(tmp_path, change):
    _make_tree(tmp_path, {"a.txt": b"alpha", "sub/b.txt": b"beta"})
    before = digest_tree(tmp_path).root_digest

    change(tmp_path)

    assert digest_tree(tmp_path).root_digest != before


def test_empty_subdirectories_are_not_listed(tmp_path):
    (tmp_path / "empty" / "nested").mkdir(parents=True)

    assert digest_tree(tmp_path).files == ()


def test_component_pattern_ignores_files_and_prunes_directories(tmp_path):
    _make_tree(
        tmp_path,
        {
            "keep.py": b"k",
            "skip.pyc": b"s",
            "pkg/mod.pyc": b"m",
            "__pycache__/x.py": b"x",
            "pkg/__pycache__/y.py": b"y",
        },
    )

    tree = digest_tree(tmp_path, ignore=["*.pyc", "__pycache__"])

    assert _paths(tree) == ["keep.py"]


def test_path_pattern_matches_full_relative_path_only(tmp_path):
    _make_tree(tmp_path, {"build/out.txt": b"o", "src/build/out.txt": b"s"})

    tree = digest_tree(tmp_path, ignore=("build",))
    assert _paths(tree) == []

    tree = digest_tree(tmp_path, ignore=("build/*",))
    assert _paths(tree) == ["src/build/out.txt"]


def test_ignore_patterns_are_case_sensitive(tmp_path):
    _make_tree(tmp_path, {"README.md": b"r", "notes.md": b"n"})

    assert _paths(digest_tree(tmp_path, ignore=["readme.md"])) == ["README.md", "notes.md"]


def test_ignore_accepts_any_iterable(tmp_path):
    _make_tree(tmp_path, {"a.log": b"", "b.txt": b""})

    tree = digest_tree(tmp_path, ignore=(pattern for pattern in ["*.log"]))

    assert _paths(tree) == ["b.txt"]


def test_ignored_files_do_not_affect_root_digest(tmp_path):
    _make_tree(tmp_path, {"a.txt": b"a"})
    before = digest_tree(tmp_path, ignore=["*.tmp"])

    (tmp_path / "scratch.tmp").write_bytes(b"noise")

    assert digest_tree(tmp_path, ignore=["*.tmp"]) == before


def test_symlinked_file_is_rejected(tmp_path):
    _make_tree(tmp_path, {"real.txt": b"r"})
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")

    with pytest.raises(DigestError, match="symlinks are not supported: link.txt"):
        digest_tree(tmp_path)


def test_symlinked_directory_is_rejected(tmp_path):
    _make_tree(tmp_path / "root", {"sub/f.txt": b"f"})
    (tmp_path / "root" / "sub" / "loop").symlink_to(tmp_path / "root", target_is_directory=True)

    with pytest.raises(DigestError, match="symlinks are not supported: sub/loop"):
        digest_tree(tmp_path / "root")


def test_dangling_symlink_is_rejected(tmp_path):
    (tmp_path / "dangling").symlink_to(tmp_path / "missing")

    with pytest.raises(DigestError, match="symlinks are not supported"):
        digest_tree(tmp_path)


def test_ignored_symlink_is_skipped(tmp_path):
    _make_tree(tmp_path, {"real.txt": b"r"})
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")

    assert _paths(digest_tree(tmp_path, ignore=["link.txt"])) == ["real.txt"]


def test_symlink_root_is_rejected(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)

    with pytest.raises(DigestError, match="root is a symlink"):
        digest_tree(tmp_path / "alias")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
def test_non_regular_file_is_rejected(tmp_path):
    os.mkfifo(tmp_path / "pipe")

    with pytest.raises(DigestError, match="unsupported file type: pipe"):
        digest_tree(tmp_path)


def test_missing_root_is_rejected(tmp_path):
    with pytest.raises(DigestError, match="root does not exist"):
        digest_tree(tmp_path / "nope")


def test_file_root_is_rejected(tmp_path):
    _make_tree(tmp_path, {"file.txt": b""})

    with pytest.raises(DigestError, match="root is not a directory"):
        digest_tree(tmp_path / "file.txt")


@pytest.mark.parametrize(
    ("root", "message"),
    [("", "root must not be empty"), (42, "root must be a str or os.PathLike, got int"), (None, "got NoneType")],
)
def test_invalid_root_type(root, message):
    with pytest.raises(DigestError, match=message):
        digest_tree(root)


@pytest.mark.parametrize(
    ("ignore", "message"),
    [
        ("*.pyc", "not a single string"),
        (b"*.pyc", "not a single string"),
        (5, "ignore must be iterable, got int"),
        (["ok", 3], r"ignore\[1\] must be a str, got int"),
        ([""], r"ignore\[0\] must not be empty"),
        (["/abs"], r"ignore\[0\] must not start or end with '/'"),
        (["dir/"], r"ignore\[0\] must not start or end with '/'"),
    ],
)
def test_invalid_ignore_patterns(tmp_path, ignore, message):
    with pytest.raises(DigestError, match=message):
        digest_tree(tmp_path, ignore=ignore)


def test_digest_error_is_value_error():
    assert issubclass(DigestError, ValueError)


def test_manifest_json_is_canonical(tmp_path):
    _make_tree(tmp_path, {"b": b"2", "a": b"1"})
    tree = digest_tree(tmp_path)

    text = manifest_to_json(tree)
    document = json.loads(text)

    assert text.endswith("\n")
    assert text == json.dumps(document, indent=2, sort_keys=True) + "\n"
    assert document == {
        "algorithm": "sha256",
        "files": [
            {"path": "a", "sha256": _sha(b"1"), "size": 1},
            {"path": "b", "sha256": _sha(b"2"), "size": 1},
        ],
        "root_digest": tree.root_digest,
        "version": 1,
    }


def test_manifest_round_trip(tmp_path):
    _make_tree(tmp_path, {"dir/one.txt": b"one", "two.txt": b"two", "empty": b""})
    tree = digest_tree(tmp_path)

    assert manifest_from_json(manifest_to_json(tree)) == tree


def test_empty_manifest_round_trip(tmp_path):
    tree = digest_tree(tmp_path)

    assert manifest_from_json(manifest_to_json(tree)) == tree


def test_manifest_to_json_rejects_non_tree():
    with pytest.raises(DigestError, match="tree must be a TreeDigest, got dict"):
        manifest_to_json({})


def _expected_root(files):
    records = "".join(f"{entry.sha256} {entry.size} {entry.path}\0" for entry in files)
    return _sha(records.encode())


def _manifest(**overrides):
    files = (FileDigest(path="a.txt", size=1, sha256=_sha(b"a")),)
    document = json.loads(manifest_to_json(TreeDigest(root_digest=_expected_root(files), files=files)))
    document.update(overrides)
    return json.dumps(document)


def test_root_digest_combines_sorted_file_records(tmp_path):
    _make_tree(tmp_path, {"b": b"2", "a/c": b"13"})
    tree = digest_tree(tmp_path)

    assert tree.root_digest == _expected_root(tree.files)


def test_valid_manifest_helper_parses():
    tree = manifest_from_json(_manifest())

    assert _paths(tree) == ["a.txt"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "manifest is not valid JSON"),
        ("[]", "manifest must be a JSON object"),
        ('{"version": 1}', "manifest keys must be exactly"),
        (_manifest(extra=1), "manifest keys must be exactly"),
        (_manifest(version=2), "unsupported manifest version: 2"),
        (_manifest(version=True), "unsupported manifest version: True"),
        (_manifest(algorithm="md5"), "unsupported algorithm: 'md5'"),
        (_manifest(root_digest="ABC"), "root_digest must be a 64-character"),
        (_manifest(files={}), "files must be a JSON array"),
        (_manifest(files=["a.txt"]), r"files\[0\] must be an object"),
        (_manifest(files=[{"path": "a"}]), r"files\[0\] must be an object"),
    ],
)
def test_malformed_manifest_documents(text, message):
    with pytest.raises(DigestError, match=message):
        manifest_from_json(text)


def _record(path="a.txt", size=1, sha256=None):
    return {"path": path, "size": size, "sha256": _sha(b"a") if sha256 is None else sha256}


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_record(path=""), r"files\[0\]\.path must be a non-empty string"),
        (_record(path=7), r"files\[0\]\.path must be a non-empty string"),
        (_record(path="/abs"), r"files\[0\]\.path must be a normalized relative path"),
        (_record(path="a/../b"), r"files\[0\]\.path must be a normalized relative path"),
        (_record(path="./a"), r"files\[0\]\.path must be a normalized relative path"),
        (_record(path="a//b"), r"files\[0\]\.path must be a normalized relative path"),
        (_record(size=-1), r"files\[0\]\.size must be a non-negative integer"),
        (_record(size=1.0), r"files\[0\]\.size must be a non-negative integer"),
        (_record(size=True), r"files\[0\]\.size must be a non-negative integer"),
        (_record(sha256="0" * 63), r"files\[0\]\.sha256 must be a 64-character"),
        (_record(sha256="G" * 64), r"files\[0\]\.sha256 must be a 64-character"),
    ],
)
def test_malformed_manifest_records(record, message):
    with pytest.raises(DigestError, match=message):
        manifest_from_json(_manifest(files=[record]))


def test_manifest_rejects_unsorted_or_duplicate_paths():
    with pytest.raises(DigestError, match="sorted by path with no duplicates"):
        manifest_from_json(_manifest(files=[_record(path="b"), _record(path="a")]))
    with pytest.raises(DigestError, match="sorted by path with no duplicates"):
        manifest_from_json(_manifest(files=[_record(path="a"), _record(path="a")]))


def test_manifest_rejects_mismatched_root_digest():
    with pytest.raises(DigestError, match="root_digest does not match"):
        manifest_from_json(_manifest(root_digest="0" * 64))


def test_manifest_from_json_rejects_non_string():
    with pytest.raises(DigestError, match="manifest must be a str, got bytes"):
        manifest_from_json(b"{}")
