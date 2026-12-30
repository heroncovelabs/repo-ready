import hashlib
import json
import os

import pytest

from repo_ready.d30a_digest_index_240 import (
    DigestIndexError,
    FileIndex,
    IndexEntry,
    build_index,
    check_modes,
    diff_indexes,
    index_from_json,
    index_from_records,
    is_ignored,
)


def record(path, content="x", mode=0o644):
    data = content.encode()
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "mode": mode, "size": len(data)}


def index(*records, **kwargs):
    return index_from_records(records, **kwargs)


def paths(entries):
    return [e.path for e in entries]


def test_empty_inputs():
    assert index() == FileIndex()
    assert diff_indexes(index(), index()).is_empty
    assert check_modes(index()) == ()
    assert index_from_json(index().to_json()) == index()


def test_order_is_deterministic_and_json_round_trips():
    a, b = record("b"), record("a", "")
    assert index(a, b).to_json() == index(b, a).to_json()
    assert index(a, b).digest == index(b, a).digest
    assert paths(index(a, b).entries) == ["a", "b"]
    assert index_from_json(index(a, b).to_json()) == index(a, b)


def test_diff_categories_and_mode_changes():
    old = index(record("gone", "1"), record("edit", "2"), record("chmod", "3"), record("mv", "4"))
    new = index(record("new", "5"), record("edit", "6"), record("chmod", "3", 0o755),
                record("dir/mv", "4", 0o755))
    diff = diff_indexes(old, new)
    assert paths(diff.added) == ["new"]
    assert paths(diff.removed) == ["gone"]
    assert [(c.new.path, c.content_changed, c.mode_changed) for c in diff.modified] == [
        ("chmod", False, True),
        ("edit", True, False),
    ]
    assert [(r.old.path, r.new.path, r.mode_changed) for r in diff.renamed] == [("mv", "dir/mv", True)]


def test_rename_pairing_prefers_name_then_mode_and_keeps_extras():
    old = index(record("a/one"), record("a/two", mode=0o755))
    new = index(record("b/0", mode=0o755), record("b/1"), record("b/one"))
    diff = diff_indexes(old, new)
    assert [(r.old.path, r.new.path) for r in diff.renamed] == [("a/one", "b/one"), ("a/two", "b/0")]
    assert paths(diff.added) == ["b/1"]
    assert diff.removed == ()


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("*.pyc", "a/b/c.pyc", True),
        ("*.pyc", "a/c.pyc.txt", False),
        ("build", "build/x", True),
        ("build", "builder/x", False),
        ("build/", "build", False),
        ("build/", "a/build/x", True),
        ("src/*.py", "src/a.py", True),
        ("src/*.py", "src/sub/a.py", False),
        ("src/*.py", "lib/src/a.py", False),
        ("**/tmp", "tmp", True),
        ("a/**/b", "a/b", True),
        ("a/**/b", "a/x/y/b", True),
        ("a/**", "a", False),
        ("a/**", "a/x", True),
        ("f[!0-9]", "fa", True),
        ("f[!0-9]", "f1", False),
        ("A", "a", False),
    ],
)
def test_ignore_globs(pattern, path, expected):
    assert is_ignored(path, [pattern]) is expected


@pytest.mark.parametrize(
    "ignore",
    ["*.py", None, [""], [1], ["!a"], ["/a"], ["a//b"], ["a//"], ["../a"], ["a\\b"], ["a**"],
     ["[a"], ["[]"], ["[z-a]"]],
)
def test_bad_ignore_raises(ignore):
    with pytest.raises(DigestIndexError):
        index(ignore=ignore)


@pytest.mark.parametrize(
    "change",
    [
        {"path": ""}, {"path": "/a"}, {"path": "a/../b"}, {"path": "a/"}, {"path": "a\n"},
        {"path": "\udcff"}, {"path": 1}, {"sha256": "A" * 64}, {"sha256": "a" * 63},
        {"mode": -1}, {"mode": 0o10000}, {"mode": True}, {"mode": "644"},
        {"size": -1}, {"size": 1.0}, {"size": 0}, {"extra": 1},
    ],
)
def test_malformed_records_raise(change):
    with pytest.raises(DigestIndexError):
        index({**record("a"), **change})


def test_structural_errors_raise():
    missing = record("a")
    del missing["size"]
    for records in ([missing], ["a"], None, [record("a"), record("a")],
                    [record("a"), record("a-b"), record("a/b")]):
        with pytest.raises(DigestIndexError):
            index_from_records(records)
    with pytest.raises(DigestIndexError):
        FileIndex(("a",))
    with pytest.raises(DigestIndexError):
        diff_indexes(index(), None)


@pytest.mark.parametrize(
    "text",
    [
        "", "[]", "[" * 100000, '{"version":1}', '{"version":2,"entries":[]}',
        '{"version":true,"entries":[]}', '{"version":1,"entries":{}}',
        '{"version":1,"version":1,"entries":[]}', '{"version":1,"entries":[],"x":0}',
        json.dumps({"version": 1, "entries": [None]}), None,
    ],
)
def test_bad_json_raises(text):
    with pytest.raises(DigestIndexError):
        index_from_json(text)


def test_mode_checks_and_boundaries():
    built = index(record("a", mode=0), record("b", mode=0o7777), record("c"))
    assert paths(check_modes(built)) == ["a", "b"]
    assert paths(check_modes(built, [0, 0o7777])) == ["c"]
    for allowed in ([], [0o10000], 0o644):
        with pytest.raises(DigestIndexError):
            check_modes(built, allowed)


def test_build_index_from_tree(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "skip").mkdir()
    (tmp_path / "pkg" / "a.txt").write_bytes(b"x")
    (tmp_path / "empty").write_bytes(b"")
    (tmp_path / "skip" / "junk").write_bytes(b"y")
    os.chmod(tmp_path / "pkg" / "a.txt", 0o755)
    os.chmod(tmp_path / "empty", 0o644)
    built = build_index(tmp_path, ignore=["skip/"])
    assert built == index(record("empty", ""), record("pkg/a.txt", mode=0o755))


def test_build_index_rejects_symlinks_unless_ignored(tmp_path):
    (tmp_path / "link").symlink_to("nowhere")
    with pytest.raises(DigestIndexError):
        build_index(tmp_path)
    assert build_index(tmp_path, ignore=["link"]) == FileIndex()


def test_build_index_missing_root_raises(tmp_path):
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "missing")


def test_entry_is_validated_on_direct_construction():
    with pytest.raises(DigestIndexError):
        IndexEntry("a", "0" * 64, 0o644, -1)
