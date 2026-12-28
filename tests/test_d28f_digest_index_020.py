import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_020 import (
    ContentChange,
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    canonical_json,
    diff_indexes,
    index_from_records,
    index_to_records,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha(data), size=len(data), mode=mode)


def record(**overrides: object) -> dict:
    base = {"path": "a.txt", "sha256": sha(b"a"), "size": 1, "mode": 0o644}
    base.update(overrides)
    return base


class BuildIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory_gives_empty_index(self) -> None:
        index = build_index(self.root)
        self.assertEqual(index, DigestIndex())
        self.assertEqual(canonical_json(index), "[]")

    def test_records_digest_size_mode_and_sorted_posix_paths(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        index = build_index(self.root)
        self.assertEqual(
            index.entries,
            (
                entry("a/empty", b""),
                entry("a/z.sh", b"#!/bin/sh\n", 0o755),
                entry("b.txt", b"bee"),
            ),
        )

    def test_ignore_globs_match_names_and_full_paths(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/__pycache__/mod.cpython.pyc", b"c")
        self.write("pkg/mod.py", b"m")
        self.write("build/out.bin", b"o")
        self.write("docs/build/page.html", b"p")
        index = build_index(self.root, ignore=["*.pyc", "__pycache__", "build/*"])
        self.assertEqual(
            [e.path for e in index.entries],
            ["docs/build/page.html", "keep.py", "pkg/mod.py"],
        )

    def test_ignored_directory_is_pruned(self) -> None:
        self.write(".git/objects/aa", b"x")
        self.write("src/main.py", b"y")
        index = build_index(self.root, ignore=(".git",))
        self.assertEqual([e.path for e in index.entries], ["src/main.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_recorded_or_followed(self) -> None:
        self.write("real/file.txt", b"r")
        try:
            (self.root / "link.txt").symlink_to(self.root / "real" / "file.txt")
            (self.root / "linkdir").symlink_to(self.root / "real", target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlinks")
        index = build_index(self.root)
        self.assertEqual([e.path for e in index.entries], ["real/file.txt"])

    def test_build_is_deterministic(self) -> None:
        for name in ("c", "a", "b/d", "b/c"):
            self.write(name, name.encode())
        self.assertEqual(canonical_json(build_index(self.root)), canonical_json(build_index(self.root)))

    def test_missing_root_and_file_root_are_rejected(self) -> None:
        self.write("f", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    def test_invalid_ignore_patterns_are_rejected(self) -> None:
        for bad in ("*.pyc", [""], [3], [None]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]


class EntryValidationTest(unittest.TestCase):
    def test_valid_boundary_values(self) -> None:
        IndexEntry("x", sha(b""), 0, 0)
        IndexEntry("x", sha(b""), 2**40, 0o7777)

    def test_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/./b", "../up", "a/..", "dir/", "a\\b", "nul\x00", 5, None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, sha(b""), 0, 0o644)  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for digest in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, None, b"a" * 64):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("x", digest, 0, 0o644)  # type: ignore[arg-type]

    def test_invalid_size_and_mode(self) -> None:
        for size in (-1, 1.0, True, "1", None):
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("x", sha(b""), size, 0o644)  # type: ignore[arg-type]
        for mode in (-1, 0o10000, 0o644 * 1.0, False, "644"):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("x", sha(b""), 0, mode)  # type: ignore[arg-type]

    def test_index_sorts_entries_and_rejects_duplicates(self) -> None:
        index = DigestIndex((entry("b"), entry("a")))
        self.assertEqual([e.path for e in index.entries], ["a", "b"])
        with self.assertRaisesRegex(DigestIndexError, "duplicate path: a"):
            DigestIndex((entry("a"), entry("b"), entry("a", b"other")))


class RecordsTest(unittest.TestCase):
    def test_round_trip_through_canonical_json(self) -> None:
        records = [record(path="z"), record(path="m/n", mode=0o755)]
        index = index_from_records(records)
        text = canonical_json(index)
        self.assertEqual(index_from_records(json.loads(text)), index)
        self.assertEqual([r["path"] for r in index_to_records(index)], ["m/n", "z"])
        self.assertNotIn(" ", text)
        self.assertEqual(
            text.split("},{")[0],
            '[{"mode":493,"path":"m/n","sha256":"%s","size":1' % sha(b"a"),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())
        self.assertEqual(index_to_records(DigestIndex()), [])

    def test_malformed_records_are_rejected(self) -> None:
        missing = record()
        del missing["mode"]
        cases = {
            "not a mapping": ["a.txt"],
            "missing field": [missing],
            "extra field": [record(owner="root")],
            "bad value": [record(size=-5)],
            "duplicate": [record(), record()],
        }
        for name, records in cases.items():
            with self.subTest(name), self.assertRaises(DigestIndexError):
                index_from_records(records)

    def test_records_container_must_be_iterable_of_mappings(self) -> None:
        for bad in ("abc", b"abc", record()):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                index_from_records(bad)  # type: ignore[arg-type]

    def test_error_names_record_position(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "record 1"):
            index_from_records([record(), 7])  # type: ignore[list-item]


class DiffIndexesTest(unittest.TestCase):
    def test_identical_and_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        index = DigestIndex((entry("a", b"1"), entry("b", b"2")))
        self.assertEqual(diff_indexes(index, index), IndexDiff())

    def test_added_removed_and_modified(self) -> None:
        old = DigestIndex((entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"v1")))
        new = DigestIndex((entry("keep", b"k"), entry("new", b"n"), entry("edit", b"v2")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, (ContentChange("edit", sha(b"v1"), sha(b"v2")),))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_mode_checks(self) -> None:
        old = DigestIndex((entry("run.sh", b"x", 0o644),))
        new = DigestIndex((entry("run.sh", b"x", 0o755),))
        self.assertEqual(diff_indexes(old, new).mode_changed, (ModeChange("run.sh", 0o644, 0o755),))
        self.assertTrue(diff_indexes(old, new, check_modes=False).is_empty)

    def test_content_and_mode_change_reported_together(self) -> None:
        old = DigestIndex((entry("f", b"a", 0o600),))
        new = DigestIndex((entry("f", b"b", 0o640),))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, (ModeChange("f", 0o600, 0o640),))

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old/name.txt", b"payload"), entry("other", b"o")))
        new = DigestIndex((entry("new/name.txt", b"payload"), entry("other", b"o")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old/name.txt", "new/name.txt", sha(b"payload")),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex((entry("b", b"same"), entry("a", b"same"), entry("c", b"same")))
        new = DigestIndex((entry("y", b"same"), entry("x", b"same")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename("a", "x", sha(b"same")), Rename("b", "y", sha(b"same"))),
        )
        self.assertEqual(diff.removed, ("c",))
        self.assertEqual(diff.added, ())

    def test_unchanged_copy_of_content_is_not_a_rename(self) -> None:
        old = DigestIndex((entry("a", b"same"),))
        new = DigestIndex((entry("a", b"same"), entry("b", b"same")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.renamed, ())

    def test_empty_files_pair_as_renames(self) -> None:
        diff = diff_indexes(DigestIndex((entry("x"),)), DigestIndex((entry("y"),)))
        self.assertEqual(diff.renamed, (Rename("x", "y", sha(b"")),))

    def test_diff_against_empty_index(self) -> None:
        index = DigestIndex((entry("b", b"1"), entry("a", b"2")))
        self.assertEqual(diff_indexes(DigestIndex(), index).added, ("a", "b"))
        self.assertEqual(diff_indexes(index, DigestIndex()).removed, ("a", "b"))

    def test_rejects_non_index_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
