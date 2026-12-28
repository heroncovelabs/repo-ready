import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_100 import (
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    index_from_records,
    is_ignored,
    validate_path,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


A, B, C = sha(b"a"), sha(b"b"), sha(b"c")


def record(path: str, digest: str = A, size: int = 1, mode: int = 0o644) -> dict:
    return {"path": path, "sha256": digest, "size": size, "mode": mode}


def index(*records: dict) -> DigestIndex:
    return index_from_records(records)


class TestValidation(unittest.TestCase):
    def test_accepts_normalised_paths(self) -> None:
        for path in ("a", "a/b.txt", ".hidden", "dir/.git/x", "ünï/cødé"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\x00", 3, None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                validate_path(path)

    def test_entry_rejects_bad_fields(self) -> None:
        bad = [
            ("a", "A" * 64, 0, 0),
            ("a", "a" * 63, 0, 0),
            ("a", "g" * 64, 0, 0),
            ("a", None, 0, 0),
            ("a", A, -1, 0),
            ("a", A, True, 0),
            ("a", A, 1.0, 0),
            ("a", A, 0, -1),
            ("a", A, 0, 0o10000),
            ("a", A, 0, False),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(DigestIndexError):
                IndexEntry(*args)

    def test_entry_boundary_values(self) -> None:
        self.assertEqual(IndexEntry("a", A, 0, 0).canonical, f"{A} 0000 0 a")
        self.assertEqual(IndexEntry("a", A, 2**40, 0o7777).canonical, f"{A} 7777 {2**40} a")

    def test_index_rejects_duplicates_and_foreign_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((IndexEntry("a", A, 1, 0o644), IndexEntry("a", B, 1, 0o644)))
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))


class TestIgnore(unittest.TestCase):
    def test_component_and_path_patterns(self) -> None:
        cases = [
            ("build/out.o", ["build"], True),
            ("src/build/out.o", ["build"], True),
            ("src/building.py", ["build"], False),
            ("a/b/c.pyc", ["*.pyc"], True),
            ("docs/a.md", ["docs/*.md"], True),
            ("src/docs/a.md", ["docs/*.md"], False),
            ("dist/x/y", ["dist/x"], True),
            ("Build/x", ["build"], False),
            ("a.txt", [], False),
        ]
        for path, patterns, expected in cases:
            with self.subTest(path=path, patterns=patterns):
                self.assertIs(is_ignored(path, patterns), expected)

    def test_rejects_bad_patterns(self) -> None:
        for patterns in ("*.pyc", [""], ["  "], ["/abs"], [3]):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a", patterns)


class TestIndexFromRecords(unittest.TestCase):
    def test_empty(self) -> None:
        empty = index_from_records([])
        self.assertEqual(empty.entries, ())
        self.assertEqual(empty.canonical, "")
        self.assertEqual(empty.digest, sha(b""))

    def test_sorted_canonical_and_digest(self) -> None:
        built = index(record("b/z", B, 2, 0o755), record("a", A))
        self.assertEqual(built.paths, ("a", "b/z"))
        expected = f"{A} 0644 1 a\n{B} 0755 2 b/z\n"
        self.assertEqual(built.canonical, expected)
        self.assertEqual(built.digest, sha(expected.encode()))
        self.assertEqual(built, index(record("a", A), record("b/z", B, 2, 0o755)))
        self.assertEqual(built.get("b/z"), IndexEntry("b/z", B, 2, 0o755))
        self.assertIsNone(built.get("missing"))

    def test_ignore_globs(self) -> None:
        built = index_from_records([record("keep.py"), record("x.pyc"), record("cache/a")], ignore=["*.pyc", "cache"])
        self.assertEqual(built.paths, ("keep.py",))

    def test_malformed_records(self) -> None:
        cases = [
            ["not a mapping"],
            [{"path": "a", "sha256": A, "size": 1}],
            [{**record("a"), "extra": 1}],
            [record("a", size="1")],
            [record("/a")],
            [record("a"), record("a")],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)

    def test_error_names_record_number(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "record 1"):
            index_from_records([record("a"), record("b", "bad")])

    def test_rejects_non_iterable_records(self) -> None:
        for records in ("abc", b"abc", record("a")):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)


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
        self.assertEqual(build_index(self.root).entries, ())

    def test_indexes_files_with_modes_and_ignores(self) -> None:
        self.write("b.txt", b"hello", 0o600)
        self.write("sub/a.sh", b"#!/bin/sh\n", 0o755)
        self.write("sub/skip.pyc", b"x")
        self.write("node_modules/pkg/index.js", b"x")
        built = build_index(self.root, ignore=["*.pyc", "node_modules"])
        self.assertEqual(
            built.entries,
            (
                IndexEntry("b.txt", sha(b"hello"), 5, 0o600),
                IndexEntry("sub/a.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
            ),
        )
        self.assertEqual(build_index(str(self.root), ignore=["*.pyc", "node_modules"]), built)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        self.write("real", b"data")
        (self.root / "link").symlink_to(self.root / "real")
        self.assertEqual(build_index(self.root).paths, ("real",))

    def test_rejects_missing_root_and_bad_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        same = index(record("a"))
        self.assertTrue(diff_indexes(same, same).identical)
        self.assertEqual(diff_indexes(index(), index()), IndexDiff((), (), (), (), ()))

    def test_added_removed_modified(self) -> None:
        diff = diff_indexes(
            index(record("keep"), record("gone", B), record("edit", A)),
            index(record("keep"), record("new", C), record("edit", B)),
        )
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renames, ())
        self.assertFalse(diff.identical)

    def test_size_change_alone_is_modification(self) -> None:
        diff = diff_indexes(index(record("a", A, 1)), index(record("a", A, 2)))
        self.assertEqual(diff.modified, ("a",))

    def test_mode_checks(self) -> None:
        old, new = index(record("a", mode=0o644)), index(record("a", mode=0o755))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changes, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())
        self.assertTrue(diff_indexes(old, new, check_mode=False).identical)

    def test_rename_pairing(self) -> None:
        diff = diff_indexes(index(record("old.py", A)), index(record("new.py", A)))
        self.assertEqual(diff.renames, (Rename("old.py", "new.py", A),))
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes(index(record("old", A, 1)), index(record("new", A, 2)))
        self.assertEqual((diff.added, diff.removed, diff.renames), (("new",), ("old",), ()))

    def test_duplicate_digests_pair_in_sorted_order(self) -> None:
        diff = diff_indexes(
            index(record("r2", A), record("r1", A), record("r3", A)),
            index(record("n2", A), record("n1", A)),
        )
        self.assertEqual(diff.renames, (Rename("r1", "n1", A), Rename("r2", "n2", A)))
        self.assertEqual(diff.removed, ("r3",))
        self.assertEqual(diff.added, ())

    def test_is_deterministic(self) -> None:
        old = index(record("x", A), record("y", B), record("z", C))
        new = index(record("z", C, mode=0o600), record("w", A), record("v", sha(b"v")))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_rejects_bad_arguments(self) -> None:
        good = index()
        for args in ((good, [record("a")]), ({}, good)):
            with self.subTest(args=args), self.assertRaises(DigestIndexError):
                diff_indexes(*args)
        with self.assertRaises(DigestIndexError):
            diff_indexes(good, good, check_mode=1)


if __name__ == "__main__":
    unittest.main()
