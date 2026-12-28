import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_070 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    canonical_json,
    diff_indexes,
    index_digest,
    index_from_records,
    is_ignored,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(data), len(data), mode)


class IndexEntryTests(unittest.TestCase):
    def test_valid_entry_round_trips_through_record(self) -> None:
        item = entry("src/a.py", b"hello", 0o755)
        self.assertEqual(index_from_records([item.to_record()]), (item,))

    def test_boundary_values_accepted(self) -> None:
        IndexEntry("a", "0" * 64, 0, 0)
        IndexEntry("a", "f" * 64, 2**40, 0o7777)

    def test_invalid_paths_rejected(self) -> None:
        for path in ["", "/abs", "a//b", "a/./b", "../a", "a/", "a\\b", "a\x00b", 3]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, "0" * 64, 0)  # type: ignore[arg-type]

    def test_invalid_digests_rejected(self) -> None:
        for digest in ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0)  # type: ignore[arg-type]

    def test_invalid_size_and_mode_rejected(self) -> None:
        for size in [-1, True, 1.0, "1"]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", "0" * 64, size)  # type: ignore[arg-type]
        for mode in [-1, 0o10000, False, "644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", "0" * 64, 0, mode)  # type: ignore[arg-type]


class IgnoreTests(unittest.TestCase):
    def test_component_glob_matches_at_any_depth(self) -> None:
        self.assertTrue(is_ignored("a/__pycache__/m.pyc", ["__pycache__"]))
        self.assertTrue(is_ignored("deep/x.pyc", ["*.pyc"]))
        self.assertFalse(is_ignored("a/b.py", ["*.pyc"]))

    def test_slash_glob_matches_whole_path(self) -> None:
        self.assertTrue(is_ignored("build/out.bin", ["build/*"]))
        self.assertTrue(is_ignored("build/out.bin", ["/build/*"]))
        self.assertFalse(is_ignored("src/build/out.bin", ["build/*"]))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("README.MD", ["*.md"]))

    def test_empty_ignore_matches_nothing(self) -> None:
        self.assertFalse(is_ignored("a", []))

    def test_invalid_ignore_rejected(self) -> None:
        for ignore in ["*.pyc", [""], [None]]:
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a", ignore)  # type: ignore[arg-type]


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), ())

    def test_entries_are_hashed_and_sorted(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        self.assertEqual(
            build_index(self.root),
            (
                entry("a/empty", b""),
                entry("a/z.sh", b"#!/bin/sh\n", 0o755),
                entry("b.txt", b"bee"),
            ),
        )

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/__pycache__/m.pyc", b"c")
        self.write("build/out", b"o")
        index = build_index(self.root, ignore=["*.pyc", "__pycache__", "build/*"])
        self.assertEqual([item.path for item in index], ["keep.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        self.write("real", b"r")
        (self.root / "link").symlink_to(self.root / "real")
        self.assertEqual([item.path for item in build_index(self.root)], ["real"])

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        self.write("f", b"")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    def test_build_is_deterministic(self) -> None:
        self.write("x/1", b"1")
        self.write("y/2", b"2")
        self.assertEqual(
            index_digest(build_index(self.root)), index_digest(build_index(self.root))
        )


class RecordAndCanonicalTests(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), ())
        self.assertEqual(canonical_json([]), "[]")
        self.assertEqual(index_digest([]), sha(b"[]"))

    def test_records_are_sorted(self) -> None:
        records = [entry("b").to_record(), entry("a").to_record()]
        self.assertEqual(
            [item.path for item in index_from_records(records)], ["a", "b"]
        )

    def test_malformed_records_rejected(self) -> None:
        good = entry("a").to_record()
        cases = [
            ["not a mapping"],
            [{k: v for k, v in good.items() if k != "mode"}],
            [{**good, "extra": 1}],
            [{**good, "size": "1"}],
            [good, dict(good)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)  # type: ignore[arg-type]

    def test_canonical_json_is_order_independent(self) -> None:
        a, b = entry("a", b"1"), entry("b", b"2", 0o600)
        self.assertEqual(canonical_json([a, b]), canonical_json([b, a]))
        self.assertEqual(index_digest([a, b]), index_digest([b, a]))
        self.assertEqual(
            json.loads(canonical_json([b, a])), [a.to_record(), b.to_record()]
        )

    def test_canonical_json_rejects_duplicates(self) -> None:
        with self.assertRaises(DigestIndexError):
            canonical_json([entry("a"), entry("a", b"other")])

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            index_digest([entry("a")]), index_digest([entry("a", mode=0o755)])
        )


class DiffTests(unittest.TestCase):
    def test_empty_indexes_are_identical(self) -> None:
        diff = diff_indexes([], [])
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))
        self.assertTrue(diff.identical)

    def test_added_removed_modified(self) -> None:
        old = [entry("keep"), entry("gone", b"g"), entry("edit", b"v1")]
        new = [entry("keep"), entry("new", b"n"), entry("edit", b"v2")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_mode_change_reported_unless_disabled(self) -> None:
        old = [entry("run.sh", b"s", 0o644)]
        new = [entry("run.sh", b"s", 0o755)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("run.sh", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())
        self.assertTrue(diff_indexes(old, new, check_mode=False).identical)

    def test_rename_pairs_identical_content(self) -> None:
        diff = diff_indexes([entry("old", b"c")], [entry("new", b"c")])
        self.assertEqual(diff.renamed, (Rename("old", "new", sha(b"c")),))
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_rename_pairing_is_lexicographic_with_leftovers(self) -> None:
        old = [entry("o2", b"d"), entry("o1", b"d"), entry("o3", b"d")]
        new = [entry("n2", b"d"), entry("n1", b"d")]
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename("o1", "n1", sha(b"d")), Rename("o2", "n2", sha(b"d"))),
        )
        self.assertEqual(diff.removed, ("o3",))
        self.assertEqual(diff.added, ())

    def test_rename_detection_can_be_disabled(self) -> None:
        diff = diff_indexes([entry("old")], [entry("new")], detect_renames=False)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))
        self.assertEqual(diff.renamed, ())

    def test_diff_is_independent_of_input_order(self) -> None:
        old = [entry("a", b"1"), entry("b", b"2"), entry("c", b"3")]
        new = [entry("c", b"4"), entry("d", b"2"), entry("a", b"1", 0o600)]
        self.assertEqual(diff_indexes(old, new), diff_indexes(old[::-1], new[::-1]))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([entry("a"), entry("a")], [])
        with self.assertRaises(DigestIndexError):
            diff_indexes([], [entry("a"), entry("a", b"y")])


if __name__ == "__main__":
    unittest.main()
