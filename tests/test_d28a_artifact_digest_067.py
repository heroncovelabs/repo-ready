import hashlib
import json
import os

import pytest

from repo_ready.d28a_artifact_digest_067 import (
    MANIFEST_VERSION,
    DigestError,
    FileDigest,
    TreeDigest,
    digest_tree,
    parse_manifest,
    to_manifest,
    to_manifest_json,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def tree(tmp_path):
    _write(tmp_path, "b.txt", b"bravo")
    _write(tmp_path, "a.txt", b"alpha")
    _write(tmp_path, "sub/c.bin", b"\x00\x01\x02")
    _write(tmp_path, "sub/deeper/d.txt", b"")
    return tmp_path


def test_digest_tree_hashes_files_sorted_by_path(tree):
    result = digest_tree(tree)

    assert result.files == (
        FileDigest("a.txt", 5, _sha(b"alpha")),
        FileDigest("b.txt", 5, _sha(b"bravo")),
        FileDigest("sub/c.bin", 3, _sha(b"\x00\x01\x02")),
        FileDigest("sub/deeper/d.txt", 0, EMPTY_SHA256),
    )
    assert result.total_size == 13


def test_tree_sha256_matches_sha256sum_style_lines(tree):
    result = digest_tree(tree)

    lines = "".join(f"{entry.sha256}  {entry.path}\n" for entry in result.files)
    assert result.tree_sha256 == _sha(lines.encode())


def test_digest_tree_accepts_str_root_and_is_repeatable(tree):
    assert digest_tree(str(tree)) == digest_tree(tree)


def test_digest_is_independent_of_creation_order(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    for name in ("z", "m", "a"):
        _write(first, f"{name}/file", name.encode())
    for name in ("a", "m", "z"):
        _write(second, f"{name}/file", name.encode())

    assert digest_tree(first) == digest_tree(second)


def test_content_change_changes_tree_digest(tree):
    before = digest_tree(tree)
    _write(tree, "a.txt", b"alpha!")

    assert digest_tree(tree).tree_sha256 != before.tree_sha256


def test_rename_changes_tree_digest(tree):
    before = digest_tree(tree)
    (tree / "a.txt").rename(tree / "a2.txt")

    assert digest_tree(tree).tree_sha256 != before.tree_sha256


def test_empty_directory_yields_empty_digest(tmp_path):
    result = digest_tree(tmp_path)

    assert result == TreeDigest(files=(), tree_sha256=EMPTY_SHA256)
    assert result.total_size == 0


def test_empty_subdirectories_are_not_listed(tmp_path):
    (tmp_path / "empty" / "nested").mkdir(parents=True)

    assert digest_tree(tmp_path).files == ()


def test_large_file_spanning_multiple_chunks(tmp_path):
    data = bytes(range(256)) * 1024
    _write(tmp_path, "big.bin", data)

    assert digest_tree(tmp_path).files == (FileDigest("big.bin", len(data), _sha(data)),)


def test_ignore_by_file_name_glob_anywhere(tree):
    _write(tree, "sub/x.pyc", b"compiled")
    _write(tree, "y.pyc", b"compiled")

    paths = [entry.path for entry in digest_tree(tree, ignore=["*.pyc"]).files]

    assert paths == ["a.txt", "b.txt", "sub/c.bin", "sub/deeper/d.txt"]


def test_ignore_directory_name_skips_subtree(tree):
    paths = [entry.path for entry in digest_tree(tree, ignore=("deeper",)).files]

    assert paths == ["a.txt", "b.txt", "sub/c.bin"]


def test_ignore_full_relative_path_glob(tree):
    paths = [entry.path for entry in digest_tree(tree, ignore=("sub/*.bin",)).files]

    assert paths == ["a.txt", "b.txt", "sub/deeper/d.txt"]


def test_ignore_is_case_sensitive(tree):
    paths = [entry.path for entry in digest_tree(tree, ignore=("A.TXT",)).files]

    assert "a.txt" in paths


def test_ignore_everything_yields_empty_digest(tree):
    assert digest_tree(tree, ignore=("*",)).files == ()


def test_ignore_accepts_generator(tree):
    result = digest_tree(tree, ignore=(pattern for pattern in ["b.txt"]))

    assert [entry.path for entry in result.files] == [
        "a.txt",
        "sub/c.bin",
        "sub/deeper/d.txt",
    ]


def test_symlinked_file_is_rejected(tree):
    os.symlink(tree / "a.txt", tree / "link.txt")

    with pytest.raises(DigestError, match="symlinks are not supported: link.txt"):
        digest_tree(tree)


def test_symlinked_directory_is_rejected(tree):
    os.symlink(tree / "sub", tree / "sub" / "loop")

    with pytest.raises(DigestError, match="symlinks are not supported: sub/loop"):
        digest_tree(tree)


def test_dangling_symlink_is_rejected(tree):
    os.symlink(tree / "missing", tree / "dangling")

    with pytest.raises(DigestError, match="symlinks are not supported: dangling"):
        digest_tree(tree)


def test_ignored_symlink_is_skipped(tree):
    expected = digest_tree(tree)
    os.symlink(tree / "a.txt", tree / "link.txt")

    assert digest_tree(tree, ignore=["link.txt"]) == expected


def test_symlinked_root_is_rejected(tree, tmp_path_factory):
    link = tmp_path_factory.mktemp("links") / "root"
    os.symlink(tree, link)

    with pytest.raises(DigestError, match="root is a symlink"):
        digest_tree(link)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires mkfifo")
def test_special_file_is_rejected(tmp_path):
    os.mkfifo(tmp_path / "pipe")

    with pytest.raises(DigestError, match="unsupported file type: pipe"):
        digest_tree(tmp_path)


def test_missing_root_is_rejected(tmp_path):
    with pytest.raises(DigestError, match="root does not exist"):
        digest_tree(tmp_path / "nope")


def test_file_root_is_rejected(tree):
    with pytest.raises(DigestError, match="root is not a directory"):
        digest_tree(tree / "a.txt")


@pytest.mark.parametrize("root", ["", b""])
def test_empty_root_is_rejected(root):
    with pytest.raises(DigestError):
        digest_tree(root)


@pytest.mark.parametrize("root", [None, 42, ["dir"]])
def test_non_path_root_is_rejected(root):
    with pytest.raises(DigestError, match="root must be a path"):
        digest_tree(root)


@pytest.mark.parametrize(
    ("ignore", "message"),
    [
        ("*.pyc", "not a single str"),
        (42, "ignore must be iterable"),
        ([None], "ignore pattern must be a str"),
        ([""], "must not be empty"),
        (["   "], "must not be empty"),
        (["/abs"], "relative POSIX glob"),
        (["dir\\file"], "relative POSIX glob"),
    ],
)
def test_invalid_ignore_patterns_are_rejected(tmp_path, ignore, message):
    with pytest.raises(DigestError, match=message):
        digest_tree(tmp_path, ignore=ignore)


def test_to_manifest_structure(tree):
    result = digest_tree(tree, ignore=["sub"])

    assert to_manifest(result) == {
        "version": MANIFEST_VERSION,
        "tree_sha256": result.tree_sha256,
        "total_size": 10,
        "files": [
            {"path": "a.txt", "size": 5, "sha256": _sha(b"alpha")},
            {"path": "b.txt", "size": 5, "sha256": _sha(b"bravo")},
        ],
    }


def test_manifest_json_is_stable_and_sorted(tree):
    text = to_manifest_json(digest_tree(tree))

    assert text == to_manifest_json(digest_tree(tree))
    assert text.endswith("}\n")
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"


def test_manifest_round_trip(tree):
    result = digest_tree(tree)

    assert parse_manifest(to_manifest_json(result)) == result


def test_empty_manifest_round_trip(tmp_path):
    result = digest_tree(tmp_path)

    assert parse_manifest(to_manifest_json(result)) == result


def _manifest(tree) -> dict:
    return json.loads(to_manifest_json(digest_tree(tree)))


def test_parse_manifest_rejects_non_str():
    with pytest.raises(DigestError, match="manifest must be a str"):
        parse_manifest(b"{}")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "not valid JSON"),
        ("{", "not valid JSON"),
        ("[]", "must be a JSON object"),
        ('{"version": 2, "files": []}', "unsupported manifest version"),
        ('{"version": 1}', "'files' must be a list"),
        ('{"version": 1, "files": {}}', "'files' must be a list"),
    ],
)
def test_parse_manifest_rejects_malformed_documents(text, message):
    with pytest.raises(DigestError, match=message):
        parse_manifest(text)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ("a.txt", "must have exactly path, size and sha256"),
        ({"path": "a.txt", "size": 1}, "must have exactly path, size and sha256"),
        ({"path": "a.txt", "size": 1, "sha256": EMPTY_SHA256, "x": 1}, "must have exactly"),
        ({"path": "", "size": 0, "sha256": EMPTY_SHA256}, "invalid path"),
        ({"path": "/abs", "size": 0, "sha256": EMPTY_SHA256}, "invalid path"),
        ({"path": "a/../b", "size": 0, "sha256": EMPTY_SHA256}, "invalid path"),
        ({"path": "./a", "size": 0, "sha256": EMPTY_SHA256}, "invalid path"),
        ({"path": "a\\b", "size": 0, "sha256": EMPTY_SHA256}, "invalid path"),
        ({"path": 7, "size": 0, "sha256": EMPTY_SHA256}, "invalid path"),
        ({"path": "a", "size": -1, "sha256": EMPTY_SHA256}, "invalid size"),
        ({"path": "a", "size": True, "sha256": EMPTY_SHA256}, "invalid size"),
        ({"path": "a", "size": 1.0, "sha256": EMPTY_SHA256}, "invalid size"),
        ({"path": "a", "size": 0, "sha256": "abc"}, "invalid sha256"),
        ({"path": "a", "size": 0, "sha256": EMPTY_SHA256.upper()}, "invalid sha256"),
        ({"path": "a", "size": 0, "sha256": None}, "invalid sha256"),
    ],
)
def test_parse_manifest_rejects_malformed_records(record, message):
    text = json.dumps({"version": 1, "files": [record]})

    with pytest.raises(DigestError, match=rf"file record 0 .*{message}"):
        parse_manifest(text)


def test_parse_manifest_rejects_unsorted_files(tree):
    data = _manifest(tree)
    data["files"].reverse()

    with pytest.raises(DigestError, match="sorted by path"):
        parse_manifest(json.dumps(data))


def test_parse_manifest_rejects_duplicate_paths(tree):
    data = _manifest(tree)
    data["files"].insert(0, data["files"][0])

    with pytest.raises(DigestError, match="without duplicates"):
        parse_manifest(json.dumps(data))


def test_parse_manifest_rejects_wrong_tree_digest(tree):
    data = _manifest(tree)
    data["tree_sha256"] = EMPTY_SHA256

    with pytest.raises(DigestError, match="tree_sha256 does not match"):
        parse_manifest(json.dumps(data))


def test_parse_manifest_rejects_wrong_total_size(tree):
    data = _manifest(tree)
    data["total_size"] += 1

    with pytest.raises(DigestError, match="total_size does not match"):
        parse_manifest(json.dumps(data))


def test_digest_tree_has_no_side_effects(tree):
    before = sorted(str(path.relative_to(tree)) for path in tree.rglob("*"))
    digest_tree(tree)
    to_manifest_json(digest_tree(tree))

    assert sorted(str(path.relative_to(tree)) for path in tree.rglob("*")) == before
