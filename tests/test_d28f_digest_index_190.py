import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_190 import (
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
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha(data), size=len(data), mode=mode)


def record(**overrides: object) -> dict:
    base = {"path": "a.txt", "sha256": sha(b"a"), "size": 1, "mode": 0o644}
    base.update(overrides)
    return base


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relpath: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory_gives_empty_index(self) -> None:
        index = build_index(self.root)
        self.assertEqual(index.entries, ())
        self.assertEqual(index.to_json(), "[]")

    def test_records_digest_size_mode_sorted_by_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.sh", b"#!/bin/sh\n", mode=0o755)
        self.write("a/empty", b"")
        index = build_index(self.root)
        self.assertEqual(index.paths(), ("a/empty", "a/z.sh", "b.txt"))
        self.assertEqual(index.get("b.txt"), IndexEntry("b.txt", sha(b"bee"), 3, 0o644))
        self.assertEqual(index.get("a/z.sh").mode, 0o755)
        self.assertEqual(index.get("a/empty").sha256, sha(b""))
        self.assertIsNone(index.get("missing"))

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/deep.pyc", b"d")
        self.write("build/out.bin", b"o")
        self.write("pkg/build/kept.txt", b"k")
        index = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual(index.paths(), ("keep.py", "pkg/build/kept.txt"))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        self.write("real/file.txt", b"r")
        (self.root / "link.txt").symlink_to(self.root / "real" / "file.txt")
        (self.root / "linkdir").symlink_to(self.root / "real", target_is_directory=True)
        self.assertEqual(build_index(self.root).paths(), ("real/file.txt",))

    def test_canonical_json_is_stable(self) -> None:
        self.write("b", b"2")
        self.write("a", b"1")
        first = build_index(self.root).to_json()
        self.assertEqual(first, build_index(self.root).to_json())
        self.assertEqual([item["path"] for item in json.loads(first)], ["a", "b"])
        self.assertNotIn(" ", first)

    def test_round_trip_through_records(self) -> None:
        self.write("x/y.txt", b"data", mode=0o600)
        index = build_index(self.root)
        self.assertEqual(index_from_records(json.loads(index.to_json())), index)

    def test_root_must_be_directory(self) -> None:
        self.write("file", b"f")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_invalid_ignore_globs(self) -> None:
        for bad in ("*.pyc", [""], ["  "], [3]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]


class IsIgnoredTests(unittest.TestCase):
    def test_matches_path_or_ancestor(self) -> None:
        self.assertTrue(is_ignored("node_modules/a/b.js", ["node_modules"]))
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertFalse(is_ignored("src/x.py", ["*.pyc"]))
        self.assertFalse(is_ignored("anything", []))

    def test_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("README.MD", ["*.md"]))

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../x", ["*"])


class EntryValidationTests(unittest.TestCase):
    def test_boundary_values_accepted(self) -> None:
        IndexEntry("a", sha(b""), 0, 0)
        IndexEntry("a", sha(b""), 0, 0o7777)

    def test_invalid_paths(self) -> None:
        for bad in ("", "/abs", "a//b", "./a", "a/../b", "a/", "a\\b", "a\x00", 5, None):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                IndexEntry(bad, sha(b""), 0, 0)  # type: ignore[arg-type]

    def test_invalid_digest(self) -> None:
        for bad in ("", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=bad), self.assertRaises(DigestIndexError):
                IndexEntry("a", bad, 0, 0)  # type: ignore[arg-type]

    def test_invalid_size_and_mode(self) -> None:
        for size in (-1, 1.0, True, "1"):
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", sha(b""), size, 0)  # type: ignore[arg-type]
        for mode in (-1, 0o10000, False, "644"):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", sha(b""), 0, mode)  # type: ignore[arg-type]


class DigestIndexTests(unittest.TestCase):
    def test_entries_sorted_regardless_of_input_order(self) -> None:
        index = DigestIndex((entry("b"), entry("a/c"), entry("a")))
        self.assertEqual(index.paths(), ("a", "a/c", "b"))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a", b"1"), entry("a", b"2")))

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(({"path": "a"},))  # type: ignore[arg-type]


class IndexFromRecordsTests(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())

    def test_valid_records(self) -> None:
        index = index_from_records([record(path="z"), record(path="a")])
        self.assertEqual(index.paths(), ("a", "z"))

    def test_rejects_non_iterable_of_mappings(self) -> None:
        for bad in ("abc", b"abc", record()):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                index_from_records(bad)  # type: ignore[arg-type]

    def test_malformed_records_name_position(self) -> None:
        missing = record()
        del missing["mode"]
        cases = [
            ["not a mapping"],
            [missing],
            [record(extra=1)],
            [record(size=-5)],
            [record(path="/etc/passwd")],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(DigestIndexError, r"^record 0: "):
                    index_from_records(records)

    def test_duplicate_records_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([record(), record()])


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)
        index = DigestIndex((entry("a"),))
        self.assertEqual(diff_indexes(index, index), IndexDiff())

    def test_added_removed_modified(self) -> None:
        old = DigestIndex((entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"1")))
        new = DigestIndex((entry("keep", b"k"), entry("new", b"n"), entry("edit", b"2")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_clean)

    def test_mode_changes_respect_check_mode(self) -> None:
        old = DigestIndex((entry("run.sh", mode=0o644),))
        new = DigestIndex((entry("run.sh", mode=0o755),))
        self.assertEqual(diff_indexes(old, new).mode_changed, (ModeChange("run.sh", 0o644, 0o755),))
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_clean)

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old/a.txt", b"same"),))
        new = DigestIndex((entry("new/a.txt", b"same"),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old/a.txt", "new/a.txt", sha(b"same")),))
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_rename_pairing_is_deterministic_with_duplicates(self) -> None:
        old = DigestIndex((entry("o2", b"d"), entry("o1", b"d"), entry("o3", b"d")))
        new = DigestIndex((entry("n2", b"d"), entry("n1", b"d"), entry("other", b"z")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename("o1", "n1", sha(b"d")), Rename("o2", "n2", sha(b"d"))),
        )
        self.assertEqual(diff.removed, ("o3",))
        self.assertEqual(diff.added, ("other",))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), DigestIndex(), check_mode=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
