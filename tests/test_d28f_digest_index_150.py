import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_150 import (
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


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha(data), size=len(data), mode=mode)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex(entries)


class ValidationTest(unittest.TestCase):
    def test_valid_paths(self) -> None:
        for path in ("a", "a/b.txt", "dir with space/f", ".hidden/x"):
            self.assertEqual(validate_path(path), path)

    def test_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\x00"):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                validate_path(path)
        with self.assertRaises(DigestIndexError):
            validate_path(3)

    def test_entry_digest_validation(self) -> None:
        for bad in ("", "A" * 64, "g" * 64, "a" * 63, "a" * 65, None):
            with self.subTest(sha256=bad), self.assertRaises(DigestIndexError):
                IndexEntry("f", bad, 0, 0o644)

    def test_entry_size_and_mode_boundaries(self) -> None:
        digest = sha(b"")
        IndexEntry("f", digest, 0, 0)
        IndexEntry("f", digest, 0, 0o7777)
        for size, mode in ((-1, 0), (0, -1), (0, 0o10000), (True, 0), (0, False), (1.0, 0), (0, "644")):
            with self.subTest(size=size, mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("f", digest, size, mode)


class DigestIndexTest(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex(())
        self.assertEqual(empty.entries, ())
        self.assertEqual(empty.canonical(), "")
        self.assertEqual(empty.digest(), sha(b""))

    def test_entries_sorted_and_canonical(self) -> None:
        a, b = entry("b", b"2", 0o755), entry("a", b"1")
        built = index(a, b)
        self.assertEqual(built.paths(), ("a", "b"))
        self.assertEqual(
            built.canonical(),
            f"{sha(b'1')} 0644 1 a\n{sha(b'2')} 0755 1 b\n",
        )
        self.assertEqual(built.digest(), index(b, a).digest())
        self.assertEqual(built, index(b, a))

    def test_get(self) -> None:
        built = index(entry("a"))
        self.assertEqual(built.get("a"), entry("a"))
        self.assertIsNone(built.get("missing"))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a", b"1"), entry("a", b"2"))

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class RecordsTest(unittest.TestCase):
    def record(self, **overrides: object) -> dict:
        base = {"path": "a", "sha256": sha(b"x"), "size": 1, "mode": 0o644}
        base.update(overrides)
        return base

    def test_happy_path(self) -> None:
        built = index_from_records([self.record(path="b"), self.record()])
        self.assertEqual(built, index(entry("a"), entry("b")))

    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex(()))

    def test_malformed_records(self) -> None:
        missing = self.record()
        del missing["mode"]
        cases = [
            ["not a mapping"],
            [missing],
            [self.record(extra=1)],
            [self.record(size="1")],
            [self.record(path="../a")],
            [self.record(sha256="zz")],
            [self.record(), self.record()],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)


class IgnoreTest(unittest.TestCase):
    def test_component_globs(self) -> None:
        self.assertTrue(is_ignored("a/b/c.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/x.txt", ["build"]))
        self.assertFalse(is_ignored("rebuild/x.txt", ["build"]))
        self.assertFalse(is_ignored("a.py", ["*.pyc"]))

    def test_path_globs(self) -> None:
        self.assertTrue(is_ignored("docs/api/x.md", ["docs/api"]))
        self.assertTrue(is_ignored("docs/api/x.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("src/docs/api/x.md", ["docs/api"]))

    def test_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_empty_globs(self) -> None:
        self.assertFalse(is_ignored("a", []))

    def test_invalid_globs(self) -> None:
        for globs in ("*.pyc", [""], [None]):
            with self.subTest(globs=globs), self.assertRaises(DigestIndexError):
                is_ignored("a", globs)  # type: ignore[arg-type]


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

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_builds_sorted_index_with_modes(self) -> None:
        self.write("z.txt", b"zed")
        self.write("a/b.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        built = build_index(self.root)
        self.assertEqual(
            built,
            index(
                entry("a/b.sh", b"#!/bin/sh\n", 0o755),
                entry("a/empty", b""),
                entry("z.txt", b"zed"),
            ),
        )
        self.assertEqual(built.digest(), build_index(str(self.root)).digest())

    def test_ignore_globs_prune(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("build/out.bin", b"o")
        self.write("src/build/deep.txt", b"o")
        built = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual(built.paths(), ("keep.py",))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_skipped(self) -> None:
        self.write("real", b"r")
        (self.root / "link").symlink_to(self.root / "real")
        self.assertEqual(build_index(self.root).paths(), ("real",))

    def test_invalid_root(self) -> None:
        self.write("file", b"f")
        for root in (self.root / "missing", self.root / "file"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)

    def test_invalid_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class DiffTest(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).is_empty)
        same = index(entry("a"), entry("b", b"2"))
        self.assertEqual(
            diff_indexes(same, same), IndexDiff((), (), (), (), ())
        )

    def test_added_removed_modified(self) -> None:
        old = index(entry("keep"), entry("gone", b"g"), entry("edit", b"1"))
        new = index(entry("keep"), entry("edit", b"2"), entry("fresh", b"f"))
        result = diff_indexes(old, new)
        self.assertEqual(result.added, ("fresh",))
        self.assertEqual(result.removed, ("gone",))
        self.assertEqual(result.modified, ("edit",))
        self.assertEqual(result.renames, ())
        self.assertFalse(result.is_empty)

    def test_content_change_with_mode_change_is_modified_only(self) -> None:
        old = index(entry("a", b"1", 0o644))
        new = index(entry("a", b"2", 0o755))
        result = diff_indexes(old, new)
        self.assertEqual(result.modified, ("a",))
        self.assertEqual(result.mode_changes, ())

    def test_mode_changes(self) -> None:
        old = index(entry("a", mode=0o644))
        new = index(entry("a", mode=0o755))
        self.assertEqual(
            diff_indexes(old, new).mode_changes, (ModeChange("a", 0o644, 0o755),)
        )
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_empty)

    def test_rename_pairing(self) -> None:
        old = index(entry("old.txt", b"same", 0o644))
        new = index(entry("new.txt", b"same", 0o755))
        result = diff_indexes(old, new)
        self.assertEqual(
            result.renames, (Rename("old.txt", "new.txt", sha(b"same"), True),)
        )
        self.assertEqual((result.added, result.removed), ((), ()))
        relaxed = diff_indexes(old, new, check_mode=False)
        self.assertFalse(relaxed.renames[0].mode_changed)

    def test_rename_pairing_is_deterministic_with_duplicates(self) -> None:
        old = index(entry("r2", b"d"), entry("r1", b"d"), entry("r3", b"d"))
        new = index(entry("n2", b"d"), entry("n1", b"d"))
        result = diff_indexes(old, new)
        self.assertEqual(
            [(r.old_path, r.new_path) for r in result.renames],
            [("r1", "n1"), ("r2", "n2")],
        )
        self.assertEqual(result.removed, ("r3",))
        self.assertEqual(result.added, ())

    def test_rename_detection_disabled(self) -> None:
        old = index(entry("old", b"same"))
        new = index(entry("new", b"same"))
        result = diff_indexes(old, new, detect_renames=False)
        self.assertEqual((result.added, result.removed, result.renames), (("new",), ("old",), ()))

    def test_different_content_not_paired(self) -> None:
        result = diff_indexes(index(entry("old", b"1")), index(entry("new", b"2")))
        self.assertEqual((result.added, result.removed, result.renames), (("new",), ("old",), ()))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex(()))  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(()), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
