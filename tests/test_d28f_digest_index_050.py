import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_050 import (
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    index_from_records,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(data), len(data), mode)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_is_frozen(self) -> None:
        item = entry("a/b.txt", b"x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.mode = 0o600  # type: ignore[misc]

    def test_boundary_values_accepted(self) -> None:
        IndexEntry("f", "0" * 64, 0, 0)
        IndexEntry("f", "f" * 64, 2**63, 0o7777)

    def test_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/./b", "../x", "a/", "a\\b", "a\x00b", 5):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, "0" * 64, 0, 0)  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for digest in ("0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("f", digest, 0, 0)  # type: ignore[arg-type]

    def test_invalid_size_and_mode(self) -> None:
        for size in (-1, 1.0, True, "1"):
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("f", "0" * 64, size, 0)  # type: ignore[arg-type]
        for mode in (-1, 0o10000, False, 0.5):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("f", "0" * 64, 0, mode)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.entries, ())
        self.assertEqual(empty.canonical_text(), "")
        self.assertEqual(empty.digest, sha(b""))

    def test_from_entries_sorts(self) -> None:
        built = index(entry("b"), entry("a/z"), entry("a"))
        self.assertEqual([e.path for e in built.entries], ["a", "a/z", "b"])

    def test_rejects_unsorted_duplicates_and_bad_types(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "sorted"):
            DigestIndex((entry("b"), entry("a")))
        with self.assertRaisesRegex(DigestIndexError, "duplicate path 'a'"):
            index(entry("a"), entry("a", b"other"))
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]

    def test_canonical_text_and_digest(self) -> None:
        built = index(entry("run.sh", b"hi", 0o755), entry("a.txt", b""))
        expected = f"{sha(b'')} 0644 0 a.txt\n{sha(b'hi')} 0755 2 run.sh\n"
        self.assertEqual(built.canonical_text(), expected)
        self.assertEqual(built.digest, sha(expected.encode()))

    def test_digest_is_order_independent(self) -> None:
        items = [entry("a", b"1"), entry("b", b"2"), entry("c", b"3")]
        self.assertEqual(index(*items).digest, index(*reversed(items)).digest)
        self.assertNotEqual(index(*items).digest, index(*items[:2]).digest)


class TestIndexFromRecords(unittest.TestCase):
    def record(self, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {"path": "f", "sha256": "0" * 64, "size": 0, "mode": 0o644}
        base.update(overrides)
        return base

    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())

    def test_builds_sorted_index(self) -> None:
        built = index_from_records([self.record(path="z"), self.record(path="a")])
        self.assertEqual([e.path for e in built.entries], ["a", "z"])

    def test_malformed_records(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "record 1 must be a mapping"):
            index_from_records([self.record(), ["f"]])  # type: ignore[list-item]
        missing = self.record()
        del missing["mode"]
        with self.assertRaisesRegex(DigestIndexError, r"missing keys \['mode'\]"):
            index_from_records([missing])
        with self.assertRaisesRegex(DigestIndexError, r"unknown keys \['extra'\]"):
            index_from_records([self.record(extra=1)])
        with self.assertRaises(DigestIndexError):
            index_from_records([self.record(size="10")])
        with self.assertRaisesRegex(DigestIndexError, "duplicate"):
            index_from_records([self.record(), self.record()])


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_recursively(self) -> None:
        self.write("b.txt", b"beta")
        self.write("pkg/a.py", b"alpha")
        self.write("bin/run", b"#!/bin/sh\n", 0o755)
        built = build_index(self.root)
        self.assertEqual(
            built.entries,
            (
                entry("b.txt", b"beta"),
                entry("bin/run", b"#!/bin/sh\n", 0o755),
                entry("pkg/a.py", b"alpha"),
            ),
        )
        self.assertEqual(build_index(str(self.root)), built)  # type: ignore[arg-type]

    def test_ignore_globs(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("cache/inner/x.py", b"x")
        self.write("src/cache/y.py", b"y")
        built = build_index(self.root, ignore=["*.pyc", "cache", "*/cache"])
        self.assertEqual([e.path for e in built.entries], ["keep.py"])

    def test_skips_symlinks(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        os.symlink(self.root, self.root / "loop")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real"])

    def test_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "existing directory"):
            build_index(self.root / "missing")
        self.write("file", b"")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaisesRegex(DigestIndexError, "not a string"):
            build_index(self.root, ignore="*.pyc")
        for bad in ([""], [None]):
            with self.subTest(ignore=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)
        same = index(entry("a", b"1"))
        self.assertEqual(diff_indexes(same, same), IndexDiff((), (), (), (), ()))

    def test_added_removed_modified(self) -> None:
        old = index(entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"v1"))
        new = index(entry("keep", b"k"), entry("edit", b"v2"), entry("new", b"n"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual((diff.mode_changed, diff.renamed), ((), ()))
        self.assertFalse(diff.identical)

    def test_mode_checks(self) -> None:
        old = index(entry("run", b"x", 0o644), entry("both", b"1", 0o600))
        new = index(entry("run", b"x", 0o755), entry("both", b"2", 0o644))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.mode_changed,
            (ModeChange("both", 0o600, 0o644), ModeChange("run", 0o644, 0o755)),
        )
        self.assertEqual(diff.modified, ("both",))
        ignored = diff_indexes(old, new, check_mode=False)
        self.assertEqual((ignored.mode_changed, ignored.modified), ((), ("both",)))

    def test_rename_pairing(self) -> None:
        old = index(entry("old.txt", b"same"), entry("lost", b"unique"))
        new = index(entry("new.txt", b"same"), entry("fresh", b"other"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old.txt", "new.txt"),))
        self.assertEqual((diff.added, diff.removed), (("fresh",), ("lost",)))

    def test_rename_pairing_with_shared_digest_is_deterministic(self) -> None:
        old = index(entry("b", b"dup"), entry("a", b"dup"), entry("c", b"dup"))
        new = index(entry("y", b"dup"), entry("x", b"dup"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("a", "x"), Rename("b", "y")))
        self.assertEqual((diff.removed, diff.added), (("c",), ()))
        self.assertEqual(diff, diff_indexes(old, new))

    def test_rename_ignores_mode(self) -> None:
        old = index(entry("a", b"z", 0o644))
        new = index(entry("b", b"z", 0o755))
        self.assertEqual(diff_indexes(old, new).renamed, (Rename("a", "b"),))

    def test_rejects_non_index_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]

    def test_round_trip_with_build_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"content")
            before = build_index(root)
            (root / "a.txt").rename(root / "b.txt")
            after = build_index(root)
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (Rename("a.txt", "b.txt"),))
        self.assertEqual((diff.added, diff.removed, diff.modified), ((), (), ()))


if __name__ == "__main__":
    unittest.main()
