import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_210 import (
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
    to_records,
    validate_path,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha(data), size=len(data), mode=mode)


class ValidatePathTests(unittest.TestCase):
    def test_accepts_normalized_relative_paths(self) -> None:
        for path in ("a", "a/b.txt", ".hidden", "dir/.cfg", "a..b"):
            self.assertEqual(validate_path(path), path)

    def test_rejects_malformed_paths(self) -> None:
        bad = ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\x00b")
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                validate_path(path)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            validate_path(Path("a"))


class IndexEntryTests(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        self.assertEqual(entry("a", b"", mode=0).size, 0)
        self.assertEqual(entry("a", mode=0o7777).mode, 0o7777)

    def test_invalid_digest(self) -> None:
        for digest in ("", "ab", sha(b"x").upper(), sha(b"x") + "0", "g" * 64, 5):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 1, 0o644)

    def test_invalid_size_and_mode(self) -> None:
        digest = sha(b"x")
        for size, mode in ((-1, 0o644), (True, 0o644), (1.0, 0o644),
                           (1, -1), (1, 0o10000), (1, False), (1, "644")):
            with self.subTest(size=size, mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, size, mode)

    def test_invalid_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("../escape")


class DigestIndexTests(unittest.TestCase):
    def test_empty(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.entries, ())
        self.assertEqual(index.paths, ())
        self.assertIsNone(index.get("a"))

    def test_sorts_entries_and_looks_up(self) -> None:
        index = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual(index.paths, ("a", "a/z", "b"))
        self.assertEqual(index.get("a/z"), entry("a/z"))
        self.assertEqual(DigestIndex([entry("b"), entry("a")]).entries, index.entries[::2])

    def test_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", b"y")))
        with self.assertRaises(DigestIndexError):
            DigestIndex(({"path": "a"},))  # type: ignore[arg-type]


class IsIgnoredTests(unittest.TestCase):
    def test_matches_full_path_parent_and_basename(self) -> None:
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/a.txt", ["build"]))
        self.assertTrue(is_ignored("docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("src/a.py", ["*.pyc", "build"]))
        self.assertFalse(is_ignored("a.txt", []))

    def test_is_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in ("*.pyc", [""], [None]):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a", patterns)  # type: ignore[arg-type]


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

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_digest_size_and_mode(self) -> None:
        self.write("b.txt", b"hello")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        index = build_index(str(self.root))
        self.assertEqual(
            index.entries,
            (
                IndexEntry("a/empty", sha(b""), 0, 0o644),
                IndexEntry("a/run.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
                IndexEntry("b.txt", sha(b"hello"), 5, 0o644),
            ),
        )

    def test_large_file_hashed_across_chunks(self) -> None:
        data = bytes(range(256)) * 1024
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).get("big.bin").sha256, sha(data))

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"1")
        self.write("drop.pyc", b"2")
        self.write("pkg/mod.pyc", b"3")
        self.write("build/out/a.txt", b"4")
        self.write("docs/a.md", b"5")
        self.write("docs/sub/b.md", b"6")
        self.write("docs/sub/c.txt", b"7")
        index = build_index(self.root, ignore=["*.pyc", "build", "docs/*.md"])
        self.assertEqual(index.paths, ("docs/sub/c.txt", "keep.py"))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        self.write("real/a.txt", b"a")
        os.symlink(self.root / "real" / "a.txt", self.root / "link.txt")
        os.symlink(self.root / "real", self.root / "linkdir")
        self.assertEqual(build_index(self.root).paths, ("real/a.txt",))

    def test_deterministic_across_runs(self) -> None:
        for name in ("z", "m/a", "a", "m/b"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_invalid_root_and_patterns(self) -> None:
        self.write("file", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.py")

    @unittest.skipIf(not hasattr(os, "geteuid") or os.geteuid() == 0, "root reads all")
    def test_unreadable_directory_raises(self) -> None:
        self.write("locked/a.txt", b"a")
        locked = self.root / "locked"
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o755)
        with self.assertRaises(DigestIndexError):
            build_index(self.root)


class RecordTests(unittest.TestCase):
    def test_round_trip_through_json(self) -> None:
        index = DigestIndex((entry("b", b"2", 0o600), entry("a", b"1")))
        records = to_records(index)
        self.assertEqual([r["path"] for r in records], ["a", "b"])
        restored = index_from_records(json.loads(json.dumps(records)))
        self.assertEqual(restored, index)

    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())
        self.assertEqual(to_records(DigestIndex()), [])

    def test_malformed_records(self) -> None:
        good = {"path": "a", "sha256": sha(b"x"), "size": 1, "mode": 0o644}
        cases = [
            ["not a mapping"],
            [{k: v for k, v in good.items() if k != "mode"}],
            [{**good, "extra": 1}],
            [{**good, "size": "1"}],
            [{**good, "path": "/a"}],
            [good, dict(good)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)

    def test_rejects_non_iterable_of_records(self) -> None:
        for records in ("abc", b"abc", {"path": "a"}):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)  # type: ignore[arg-type]


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        empty = DigestIndex()
        self.assertTrue(diff_indexes(empty, empty).identical)
        index = DigestIndex((entry("a"),))
        self.assertEqual(diff_indexes(index, index), IndexDiff((), (), (), (), ()))

    def test_added_removed_modified(self) -> None:
        old = DigestIndex((entry("keep"), entry("gone", b"old"), entry("edit", b"1")))
        new = DigestIndex((entry("keep"), entry("new", b"fresh"), entry("edit", b"2")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_mode_changes_can_be_disabled(self) -> None:
        old = DigestIndex((entry("run.sh", mode=0o644),))
        new = DigestIndex((entry("run.sh", mode=0o755),))
        self.assertEqual(
            diff_indexes(old, new).mode_changed, (ModeChange("run.sh", 0o644, 0o755),)
        )
        self.assertTrue(diff_indexes(old, new, check_modes=False).identical)

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old/a", b"same"), entry("other", b"o")))
        new = DigestIndex((entry("new/a", b"same"), entry("other", b"o")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old/a", "new/a", sha(b"same")),))
        self.assertEqual((diff.added, diff.removed), ((), ()))

        unpaired = diff_indexes(old, new, pair_renames=False)
        self.assertEqual((unpaired.added, unpaired.removed), (("new/a",), ("old/a",)))
        self.assertEqual(unpaired.renamed, ())

    def test_rename_pairing_is_deterministic_with_duplicates(self) -> None:
        old = DigestIndex((entry("r2", b"d"), entry("r1", b"d"), entry("r3", b"d")))
        new = DigestIndex((entry("n2", b"d"), entry("n1", b"d")))
        diff = diff_indexes(old, new)
        digest = sha(b"d")
        self.assertEqual(diff.renamed, (Rename("r1", "n1", digest), Rename("r2", "n2", digest)))
        self.assertEqual(diff.removed, ("r3",))
        self.assertEqual(diff.added, ())

    def test_rename_requires_matching_content(self) -> None:
        old = DigestIndex((entry("a", b"one"),))
        new = DigestIndex((entry("b", b"two"),))
        diff = diff_indexes(old, new)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_mode_change_across_rename(self) -> None:
        old = DigestIndex((entry("z_old", mode=0o644), entry("a", b"a", 0o600)))
        new = DigestIndex((entry("b_new", mode=0o755), entry("a", b"a", 0o640)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.mode_changed,
            (ModeChange("a", 0o600, 0o640), ModeChange("b_new", 0o644, 0o755)),
        )
        self.assertEqual(diff.renamed, (Rename("z_old", "b_new", sha(b"x")),))

    def test_rejects_non_index_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
