import hashlib
import json
import os

import pytest

from repo_ready.d30a_digest_index_210 import (
    DigestIndex,
    DigestIndexError,
    EntryPair,
    FileEntry,
    IndexDiff,
    build_index,
    diff_indexes,
    index_from_records,
)

A = "a" * 64
B = "b" * 64


def index(*specs):
    return DigestIndex(tuple(FileEntry(*spec) for spec in specs))


def paths(value):
    return [entry.path for entry in value.entries]


def test_build_index(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "empty_dir").mkdir()
    (tmp_path / "sub" / "b.txt").write_bytes(b"beta")
    (tmp_path / "a.txt").write_bytes(b"")
    os.chmod(tmp_path / "a.txt", 0o600)
    result = build_index(tmp_path)
    assert paths(result) == ["a.txt", "sub/b.txt"]
    assert result.entries[0] == FileEntry("a.txt", hashlib.sha256(b"").hexdigest(), 0o600)
    assert result.entries[1].sha256 == hashlib.sha256(b"beta").hexdigest()
    assert build_index(str(tmp_path)) == result


def test_empty_inputs(tmp_path):
    assert build_index(tmp_path) == index_from_records([]) == DigestIndex()
    assert DigestIndex().to_json() == "[]"
    assert diff_indexes(DigestIndex(), DigestIndex()) == IndexDiff()
    assert IndexDiff().identical


def test_canonical_order_and_round_trip():
    first = index(("b", B, 0), ("a", A, 0o7777))
    second = index(("a", A, 0o7777), ("b", B, 0))
    assert first == second
    assert first.digest == second.digest
    assert index_from_records(json.loads(first.to_json())) == first


@pytest.mark.parametrize(
    ("glob", "kept"),
    [
        ("*.pyc", ["build/out", "src/build", "src/pkg/m.py"]),
        ("build", ["src/pkg/m.py", "src/pkg/m.pyc", "x.pyc"]),
        ("src/*", ["build/out", "x.pyc"]),
        ("src/*.pyc", ["build/out", "src/build", "src/pkg/m.py", "src/pkg/m.pyc", "x.pyc"]),
        ("src/**/*.pyc", ["build/out", "src/build", "src/pkg/m.py", "x.pyc"]),
        ("**/pkg", ["build/out", "src/build", "x.pyc"]),
        ("[!m]*.pyc", ["build/out", "src/build", "src/pkg/m.py", "src/pkg/m.pyc"]),
        ("BUILD", ["build/out", "src/build", "src/pkg/m.py", "src/pkg/m.pyc", "x.pyc"]),
    ],
)
def test_ignore_globs(tmp_path, glob, kept):
    for name in ["build/out", "src/build", "src/pkg/m.py", "src/pkg/m.pyc", "x.pyc"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    assert paths(build_index(tmp_path, ignore=[glob])) == kept
    records = json.loads(build_index(tmp_path).to_json())
    assert paths(index_from_records(records, ignore=[glob])) == kept


def test_trailing_globstar_matches_only_below():
    records = [{"path": p, "sha256": A, "mode": 0} for p in ("src", "lib/x/y", "libx")]
    result = index_from_records(records, ignore=["src/**", "lib/**"])
    assert paths(result) == ["libx", "src"]


@pytest.mark.parametrize(
    "glob",
    ["", "/a", "a/", "a//b", "../a", "./a", "!a", "a\\b", "a**", "[a", "[]", "[!]", "[z-a]", "a\0", 1],
)
def test_invalid_globs(glob):
    with pytest.raises(DigestIndexError):
        index_from_records([], ignore=[glob])


@pytest.mark.parametrize("ignore", ["*.pyc", None, 3])
def test_ignore_must_be_a_collection(ignore):
    with pytest.raises(DigestIndexError):
        index_from_records([], ignore=ignore)


@pytest.mark.parametrize(
    "change",
    [
        {"path": ""},
        {"path": "/a"},
        {"path": "a/../b"},
        {"path": "a/"},
        {"path": "a\0"},
        {"path": "\udcff"},
        {"path": 1},
        {"sha256": "a" * 63},
        {"sha256": "a" * 65},
        {"sha256": "A" * 64},
        {"sha256": A + "\n"},
        {"sha256": None},
        {"mode": -1},
        {"mode": 0o10000},
        {"mode": True},
        {"mode": 420.0},
        {"extra": 1},
    ],
)
def test_malformed_records(change):
    record = {"path": "a", "sha256": A, "mode": 0o644, **change}
    with pytest.raises(DigestIndexError):
        index_from_records([record], ignore=["*"])


@pytest.mark.parametrize("records", [None, "ab", {}, [None], [{"path": "a"}]])
def test_malformed_record_containers(records):
    with pytest.raises(DigestIndexError):
        index_from_records(records)


@pytest.mark.parametrize("second", ["a", "a/b"])
def test_conflicting_paths(second):
    with pytest.raises(DigestIndexError):
        index(("a", A, 0), (second, B, 0))


def test_build_rejects_bad_root_and_symlinks(tmp_path):
    with pytest.raises(DigestIndexError):
        build_index(tmp_path / "missing")
    (tmp_path / "link").symlink_to("nowhere")
    with pytest.raises(DigestIndexError):
        build_index(tmp_path)
    assert build_index(tmp_path, ignore=["link"]) == DigestIndex()


def test_diff_categories():
    old = index(("same", A, 0o644), ("content", A, 0o644), ("mode", A, 0o644), ("gone", B, 0))
    new = index(("same", A, 0o644), ("content", B, 0o755), ("mode", A, 0o755), ("new", "c" * 64, 0))
    diff = diff_indexes(old, new)
    assert [p.old.path for p in diff.modified] == ["content"]
    assert [p.old.path for p in diff.mode_changed] == ["mode"]
    assert [e.path for e in diff.removed] == ["gone"]
    assert [e.path for e in diff.added] == ["new"]
    assert diff.renamed == ()
    assert not diff.identical


def test_rename_pairing_prefers_matching_mode():
    old = index(("a", A, 0o644), ("b", A, 0o755), ("c", A, 0o600))
    new = index(("x", A, 0o755), ("y", A, 0o644))
    diff = diff_indexes(old, new)
    assert diff.renamed == (
        EntryPair(old.entries[0], new.entries[1]),
        EntryPair(old.entries[1], new.entries[0]),
    )
    assert diff.removed == (old.entries[2],)
    assert diff.added == ()


def test_rename_with_mode_change_and_surplus_additions():
    diff = diff_indexes(index(("a", A, 0o644)), index(("y", A, 0o755), ("z", A, 0o755)))
    assert [(p.old.path, p.new.path, p.mode_changed) for p in diff.renamed] == [("a", "y", True)]
    assert [e.path for e in diff.added] == ["z"]


def test_diff_rejects_non_index():
    with pytest.raises(DigestIndexError):
        diff_indexes([], DigestIndex())
