import hashlib
import json
import os

import pytest

from repo_ready.d28a_artifact_digest_017 import (
    ArtifactDigestError,
    FileDigest,
    TreeDigest,
    compute_root_digest,
    digest_tree,
    parse_manifest,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root, rel_path: str, data: bytes) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "tree"
    _write(root, "b.txt", b"bravo")
    _write(root, "a.txt", b"alpha")
    _write(root, "sub/c.bin", b"\x00\x01")
    _write(root, "sub/deeper/d.txt", b"")
    return root


def test_digests_sorted_files_with_sizes_and_hashes(tree):
    result = digest_tree(tree)

    assert result.files == (
        FileDigest("a.txt", 5, _sha(b"alpha")),
        FileDigest("b.txt", 5, _sha(b"bravo")),
        FileDigest("sub/c.bin", 2, _sha(b"\x00\x01")),
        FileDigest("sub/deeper/d.txt", 0, _sha(b"")),
    )
    assert result.root_digest == compute_root_digest(result.files)


def test_result_is_independent_of_creation_order_and_location(tmp_path, tree):
    other = tmp_path / "other"
    _write(other, "sub/deeper/d.txt", b"")
    _write(other, "sub/c.bin", b"\x00\x01")
    _write(other, "a.txt", b"alpha")
    _write(other, "b.txt", b"bravo")

    assert digest_tree(other) == digest_tree(tree)
    assert digest_tree(str(tree)) == digest_tree(tree)


def test_empty_directory_has_empty_digest(tmp_path):
    result = digest_tree(tmp_path)

    assert result.files == ()
    assert result.root_digest == _sha(b"")


def test_empty_subdirectories_are_not_listed(tmp_path):
    (tmp_path / "empty" / "nested").mkdir(parents=True)

    assert digest_tree(tmp_path).files == ()


@pytest.mark.parametrize(
    "change",
    [
        lambda root: _write(root, "a.txt", b"alphA"),
        lambda root: _write(root, "new.txt", b""),
        lambda root: (root / "a.txt").rename(root / "z.txt"),
        lambda root: _write(root, "sub/deeper/d.txt", b"x"),
    ],
)
def test_root_digest_changes_with_content_paths_and_sizes(tree, change):
    before = digest_tree(tree).root_digest
    change(tree)

    assert digest_tree(tree).root_digest != before


def test_root_digest_separates_path_and_size_fields():
    digest = _sha(b"")
    one = compute_root_digest([FileDigest("a1", 0, digest)])
    two = compute_root_digest([FileDigest("a", 10, digest)])

    assert one != two


def test_ignore_pattern_matches_component_at_any_depth(tree):
    _write(tree, "__pycache__/x.pyc", b"1")
    _write(tree, "sub/__pycache__/y.pyc", b"2")

    paths = [entry.path for entry in digest_tree(tree, ignore=["__pycache__"]).files]

    assert paths == ["a.txt", "b.txt", "sub/c.bin", "sub/deeper/d.txt"]


def test_ignore_glob_on_names_and_full_paths(tree):
    names = [entry.path for entry in digest_tree(tree, ignore=("*.txt",)).files]
    nested = [entry.path for entry in digest_tree(tree, ignore=("sub/deeper",)).files]

    assert names == ["sub/c.bin"]
    assert nested == ["a.txt", "b.txt", "sub/c.bin"]


def test_ignore_is_case_sensitive(tree):
    paths = [entry.path for entry in digest_tree(tree, ignore=["A.TXT"]).files]

    assert "a.txt" in paths


def test_ignore_everything_gives_empty_digest(tree):
    assert digest_tree(tree, ignore=["*"]) == TreeDigest(_sha(b""), ())


def test_ignore_accepts_generator(tree):
    result = digest_tree(tree, ignore=(p for p in ["sub"]))

    assert [entry.path for entry in result.files] == ["a.txt", "b.txt"]


def test_rejects_file_symlink(tree):
    os.symlink(tree / "a.txt", tree / "link.txt")

    with pytest.raises(ArtifactDigestError, match="symlinks are not allowed: link.txt"):
        digest_tree(tree)


def test_rejects_directory_symlink_without_following(tree):
    os.symlink(tree / "sub", tree / "sub" / "deeper" / "loop")

    with pytest.raises(ArtifactDigestError, match="sub/deeper/loop"):
        digest_tree(tree)


def test_rejects_dangling_symlink(tree):
    os.symlink(tree / "missing", tree / "dangling")

    with pytest.raises(ArtifactDigestError, match="symlinks are not allowed"):
        digest_tree(tree)


def test_ignored_symlink_is_skipped(tree):
    os.symlink(tree / "a.txt", tree / "link.txt")

    assert digest_tree(tree, ignore=["link.txt"]) == digest_tree(tree, ignore=["link.*"])


def test_rejects_symlink_root(tmp_path, tree):
    link = tmp_path / "root-link"
    os.symlink(tree, link)

    with pytest.raises(ArtifactDigestError, match="root is a symlink"):
        digest_tree(link)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires mkfifo")
def test_rejects_special_files(tree):
    os.mkfifo(tree / "pipe")

    with pytest.raises(ArtifactDigestError, match="unsupported file type: pipe"):
        digest_tree(tree)


def test_rejects_missing_root(tmp_path):
    with pytest.raises(ArtifactDigestError, match="root is not a directory"):
        digest_tree(tmp_path / "missing")


def test_rejects_file_root(tree):
    with pytest.raises(ArtifactDigestError, match="root is not a directory"):
        digest_tree(tree / "a.txt")


@pytest.mark.parametrize("root", [None, 3, b"/tmp"])
def test_rejects_non_path_root(root):
    with pytest.raises(ArtifactDigestError, match="root must be a path"):
        digest_tree(root)


def test_rejects_string_ignore(tree):
    with pytest.raises(ArtifactDigestError, match="not a str"):
        digest_tree(tree, ignore="*.txt")


def test_rejects_non_iterable_ignore(tree):
    with pytest.raises(ArtifactDigestError, match="got int"):
        digest_tree(tree, ignore=5)


@pytest.mark.parametrize("pattern", ["", "/abs", "a\0b"])
def test_rejects_invalid_ignore_patterns(tree, pattern):
    with pytest.raises(ArtifactDigestError, match="invalid ignore pattern"):
        digest_tree(tree, ignore=[pattern])


def test_rejects_non_str_ignore_pattern(tree):
    with pytest.raises(ArtifactDigestError, match="ignore pattern must be str, got NoneType"):
        digest_tree(tree, ignore=[None])


def test_digest_tree_does_not_modify_tree(tree):
    before = sorted(str(p.relative_to(tree)) for p in tree.rglob("*"))
    digest_tree(tree)

    assert sorted(str(p.relative_to(tree)) for p in tree.rglob("*")) == before


def test_json_manifest_is_stable_and_round_trips(tree):
    result = digest_tree(tree)
    text = result.to_json()

    assert text.endswith("\n")
    assert text == digest_tree(tree).to_json()
    data = json.loads(text)
    assert data["version"] == 1
    assert data["algorithm"] == "sha256"
    assert data["root_digest"] == result.root_digest
    assert data["files"][0] == {"path": "a.txt", "sha256": _sha(b"alpha"), "size": 5}
    assert parse_manifest(text) == result


def test_empty_manifest_round_trips(tmp_path):
    result = digest_tree(tmp_path)

    assert parse_manifest(result.to_json()) == result


def _manifest(tree, **overrides) -> str:
    data = digest_tree(tree).to_manifest()
    data.update(overrides)
    return json.dumps(data)


def _manifest_with_record(tree, **overrides) -> str:
    data = digest_tree(tree).to_manifest()
    data["files"][0].update(overrides)
    return json.dumps(data)


def test_parse_rejects_non_str():
    with pytest.raises(ArtifactDigestError, match="manifest must be str"):
        parse_manifest(b"{}")


@pytest.mark.parametrize("text", ["", "{", "not json"])
def test_parse_rejects_invalid_json(text):
    with pytest.raises(ArtifactDigestError, match="not valid JSON"):
        parse_manifest(text)


def test_parse_rejects_non_object():
    with pytest.raises(ArtifactDigestError, match="must be a JSON object"):
        parse_manifest("[]")


def test_parse_rejects_missing_and_extra_keys(tree):
    data = digest_tree(tree).to_manifest()
    del data["algorithm"]
    data["extra"] = 1

    with pytest.raises(ArtifactDigestError, match="manifest keys must be exactly"):
        parse_manifest(json.dumps(data))


@pytest.mark.parametrize("version", [0, 2, "1", True, 1.0])
def test_parse_rejects_bad_version(tree, version):
    with pytest.raises(ArtifactDigestError, match="unsupported manifest version"):
        parse_manifest(_manifest(tree, version=version))


def test_parse_rejects_bad_algorithm(tree):
    with pytest.raises(ArtifactDigestError, match="unsupported algorithm: 'md5'"):
        parse_manifest(_manifest(tree, algorithm="md5"))


def test_parse_rejects_non_list_files(tree):
    with pytest.raises(ArtifactDigestError, match="'files' must be a list"):
        parse_manifest(_manifest(tree, files={}))


def test_parse_rejects_non_object_record(tree):
    with pytest.raises(ArtifactDigestError, match="record 0 must be a JSON object"):
        parse_manifest(_manifest(tree, files=["a.txt"]))


def test_parse_rejects_record_with_wrong_keys(tree):
    data = digest_tree(tree).to_manifest()
    del data["files"][1]["size"]

    with pytest.raises(ArtifactDigestError, match="record 1 keys must be exactly"):
        parse_manifest(json.dumps(data))


@pytest.mark.parametrize("path", ["", "/a.txt", "a//b", "./a", "../a", "a/", 7, None])
def test_parse_rejects_invalid_record_path(tree, path):
    with pytest.raises(ArtifactDigestError, match="record 0 has invalid path"):
        parse_manifest(_manifest_with_record(tree, path=path))


@pytest.mark.parametrize("size", [-1, 1.5, "5", True, None])
def test_parse_rejects_invalid_record_size(tree, size):
    with pytest.raises(ArtifactDigestError, match="size must be a non-negative int"):
        parse_manifest(_manifest_with_record(tree, size=size))


@pytest.mark.parametrize("digest", ["", "ab", "A" * 64, "g" * 64, "a" * 65, 0])
def test_parse_rejects_invalid_record_sha256(tree, digest):
    with pytest.raises(ArtifactDigestError, match="sha256 must be 64 lowercase hex"):
        parse_manifest(_manifest_with_record(tree, sha256=digest))


def test_parse_rejects_unsorted_files(tree):
    data = digest_tree(tree).to_manifest()
    data["files"].reverse()

    with pytest.raises(ArtifactDigestError, match="unique and sorted"):
        parse_manifest(json.dumps(data))


def test_parse_rejects_duplicate_paths(tree):
    data = digest_tree(tree).to_manifest()
    data["files"].insert(0, dict(data["files"][0]))

    with pytest.raises(ArtifactDigestError, match="unique and sorted"):
        parse_manifest(json.dumps(data))


@pytest.mark.parametrize("root_digest", ["", "0" * 63, None])
def test_parse_rejects_malformed_root_digest(tree, root_digest):
    with pytest.raises(ArtifactDigestError, match="'root_digest' must be 64"):
        parse_manifest(_manifest(tree, root_digest=root_digest))


def test_parse_rejects_mismatched_root_digest(tree):
    with pytest.raises(ArtifactDigestError, match="does not match its files"):
        parse_manifest(_manifest(tree, root_digest="0" * 64))


def test_parse_rejects_tampered_record(tree):
    with pytest.raises(ArtifactDigestError, match="does not match its files"):
        parse_manifest(_manifest_with_record(tree, size=999))
