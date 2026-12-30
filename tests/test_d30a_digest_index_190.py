import hashlib
import json
import os
from pathlib import Path

import pytest

from repo_ready.d30a_digest_index_190 import (
    DigestIndex,
    DigestIndexError,
    EntryChange,
    FileEntry,
    IndexDiff,
    build_index,
    check_modes,
    diff_indexes,
    parse_index,
)


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> FileEntry:
    return FileEntry(path, hashlib.sha256(data).hexdigest(), len(data), mode)


def write(root: Path, *paths: str) -> None:
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.encode())
        target.chmod(0o644)


def paths(index: DigestIndex) -> list[str]:
    return [item.path for item in index.entries]


def test_build_records_digest_size_mode_in_order(tmp_path: Path) -> None:
    write(tmp_path, "b", "a/z", "a.txt")
    (tmp_path / "b").chmod(0o755)
    (tmp_path / "empty-dir").mkdir()
    index = build_index(tmp_path)
    assert index.entries == (
        entry("a.txt", b"a.txt"),
        entry("a/z", b"a/z"),
        entry("b", b"b", 0o755),
    )
    assert build_index(str(tmp_path)).digest == index.digest


def test_empty_tree_and_empty_file(tmp_path: Path) -> None:
    assert build_index(tmp_path) == DigestIndex()
    (tmp_path / "e").write_bytes(b"")
    assert build_index(tmp_path).entries[0].size == 0


@pytest.mark.parametrize(
    ("glob", "kept"),
    [
        ("*.log", ["build", "src/build/out", "src/keep.py"]),
        ("build", ["src/keep.py", "x.log"]),
        ("build/", ["build", "src/keep.py", "x.log"]),
        ("src/*", ["build", "x.log"]),
        ("*/*.py", ["build", "src/build/out", "x.log"]),
        ("src/**", ["build", "x.log"]),
        ("src/**/out", ["build", "src/keep.py", "x.log"]),
        ("**", []),
        ("[!b]*", ["build"]),
        ("BUILD", ["build", "src/build/out", "src/keep.py", "x.log"]),
    ],
)
def test_ignore_globs(tmp_path: Path, glob: str, kept: list[str]) -> None:
    write(tmp_path, "build", "src/build/out", "src/keep.py", "x.log")
    assert paths(build_index(tmp_path, ignore=[glob])) == kept


@pytest.mark.parametrize(
    "glob",
    ["", "/", "/a", "a//b", "a//", "!a", "a\\b", "a**", "../a", "./a", "[a", "[]", "[z-a]", 1],
)
def test_invalid_globs(tmp_path: Path, glob: object) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, ignore=[glob])  # type: ignore[list-item]


def test_ignore_must_not_be_a_bare_string(tmp_path: Path) -> None:
    with pytest.raises(DigestIndexError):
        build_index(tmp_path, ignore="*.log")


def test_symlink_and_fifo_rejected_unless_ignored(tmp_path: Path) -> None:
    write(tmp_path, "a")
    (tmp_path / "link").symlink_to("a")
    os.mkfifo(tmp_path / "pipe")
    for ignore in (["link"], ["pipe"]):
        with pytest.raises(DigestIndexError):
            build_index(tmp_path, ignore=ignore)
    assert paths(build_index(tmp_path, ignore=["link", "pipe"])) == ["a"]


@pytest.mark.parametrize("root", ["", "missing-directory", None])
def test_invalid_root(root: object) -> None:
    with pytest.raises(DigestIndexError):
        build_index(root)  # type: ignore[arg-type]


def test_json_round_trip_is_canonical() -> None:
    index = DigestIndex((entry("é"), entry("a")))
    assert index == DigestIndex([entry("a"), entry("é")])
    assert parse_index(index.to_json()) == index
    assert DigestIndex().to_json() == '{"entries":[],"version":1}\n'


@pytest.mark.parametrize(
    "change",
    [
        {"path": ""},
        {"path": "/a"},
        {"path": "a/../b"},
        {"path": "a/"},
        {"path": "a\\b"},
        {"path": "\udcff"},
        {"sha256": "A" * 64},
        {"sha256": "a" * 63},
        {"size": -1},
        {"size": True},
        {"size": 0},
        {"mode": -1},
        {"mode": 0o10000},
        {"mode": 420.0},
        {"extra": 1},
    ],
)
def test_malformed_records(change: dict[str, object]) -> None:
    record = {"path": "a", "sha256": "a" * 64, "size": 1, "mode": 0o7777, **change}
    with pytest.raises(DigestIndexError):
        parse_index(json.dumps({"version": 1, "entries": [record]}))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        '{"entries":[]}',
        '{"entries":[],"version":2}',
        '{"entries":[],"version":true}',
        '{"entries":{},"version":1}',
        '{"entries":[1],"version":1}',
        '{"entries":[],"version":1,"version":1}',
        '{"entries":[],"version":' + "1" * 5000 + "}",
        "[" * 100_000,
    ],
)
def test_malformed_documents(text: str) -> None:
    with pytest.raises(DigestIndexError):
        parse_index(text)


def test_conflicting_paths_rejected() -> None:
    for pair in ([entry("a"), entry("a")], [entry("a"), entry("a/b")]):
        with pytest.raises(DigestIndexError):
            DigestIndex(tuple(pair))


def test_diff_categories() -> None:
    before = DigestIndex((entry("same"), entry("edit", b"1"), entry("gone", b"g")))
    after = DigestIndex((entry("same"), entry("edit", b"2", 0o755), entry("new", b"n")))
    change = EntryChange(entry("edit", b"1"), entry("edit", b"2", 0o755))
    assert diff_indexes(before, after) == IndexDiff(
        added=(entry("new", b"n"),),
        removed=(entry("gone", b"g"),),
        modified=(change,),
        mode_changed=(change,),
    )
    assert diff_indexes(before, before).identical
    assert diff_indexes(DigestIndex(), DigestIndex()).identical


def test_rename_pairing_prefers_mode_then_path_order() -> None:
    before = DigestIndex((entry("a", mode=0o755), entry("b"), entry("c")))
    after = DigestIndex((entry("d"), entry("e", mode=0o755)))
    result = diff_indexes(before, after)
    assert [(c.before.path, c.after.path) for c in result.renamed] == [("a", "e"), ("b", "d")]
    assert result.removed == (entry("c"),)
    assert result.added == ()


def test_check_modes() -> None:
    index = DigestIndex((entry("ok"), entry("bad", mode=0o4755)))
    assert check_modes(index) == (entry("bad", mode=0o4755),)
    assert check_modes(index, [0o644, 0o4755]) == ()
    with pytest.raises(DigestIndexError):
        check_modes(index, [0o10000])


def test_wrong_argument_types() -> None:
    with pytest.raises(DigestIndexError):
        diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]
    with pytest.raises(DigestIndexError):
        check_modes([])  # type: ignore[arg-type]
    with pytest.raises(DigestIndexError):
        DigestIndex("")  # type: ignore[arg-type]
