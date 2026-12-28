import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_230 import (
    ContentChange,
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    index_from_records,
    render_index,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record(path: str, data: bytes = b"", mode: int = 0o644) -> dict:
    return {"path": path, "sha256": sha(data), "size": len(data), "mode": mode}


def index(*records: dict) -> DigestIndex:
    return index_from_records(records)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_is_frozen(self) -> None:
        entry = IndexEntry("a/b.txt", sha(b"x"), 1, 0o755)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.size = 2  # type: ignore[misc]

    def test_boundary_values_accepted(self) -> None:
        IndexEntry("f", "0" * 64, 0, 0)
        IndexEntry("f", "f" * 64, 0, 0o7777)

    def test_rejects_non_canonical_paths(self) -> None:
        for path in ["", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\x00b", None]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, sha(b""), 0, 0)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, None]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("f", digest, 0, 0)  # type: ignore[arg-type]

    def test_rejects_bad_size_and_mode(self) -> None:
        for size, mode in [(-1, 0), (True, 0), (1.0, 0), (0, -1), (0, 0o10000), (0, False), (0, "644")]:
            with self.subTest(size=size, mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("f", sha(b""), size, mode)  # type: ignore[arg-type]


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.paths(), ())
        self.assertIsNone(empty.get("a"))
        self.assertEqual(render_index(empty), "")

    def test_rejects_unsorted_duplicate_or_wrong_types(self) -> None:
        a = IndexEntry("a", sha(b""), 0, 0)
        b = IndexEntry("b", sha(b""), 0, 0)
        for entries in [(b, a), (a, a), [a], ("a",)]:
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)  # type: ignore[arg-type]

    def test_get(self) -> None:
        idx = index(record("a", b"1"), record("b", b"2"))
        self.assertEqual(idx.get("b"), IndexEntry("b", sha(b"2"), 1, 0o644))
        self.assertIsNone(idx.get("c"))


class TestIndexFromRecords(unittest.TestCase):
    def test_sorts_records_by_path(self) -> None:
        idx = index(record("z"), record("a/b"), record("a"))
        self.assertEqual(idx.paths(), ("a", "a/b", "z"))

    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())

    def test_rejects_duplicates(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "duplicate path: a"):
            index(record("a"), record("a", b"x"))

    def test_rejects_malformed_records(self) -> None:
        good = record("a")
        cases = [
            ["not a mapping"],
            [{k: v for k, v in good.items() if k != "mode"}],
            [{**good, "extra": 1}],
            [{**good, "size": "0"}],
            [{**good, "path": "../a"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)  # type: ignore[arg-type]

    def test_error_names_the_record(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, r"record 1 has missing keys \['size'\]"):
            index_from_records([record("a"), {"path": "b", "sha256": sha(b""), "mode": 0}])

    def test_rejects_non_iterable_containers(self) -> None:
        for records in ["abc", b"abc", record("a")]:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)  # type: ignore[arg-type]


class TestRenderIndex(unittest.TestCase):
    def test_canonical_text(self) -> None:
        idx = index(record("b", b"bb", 0o755), record("a", b"a", 0o600))
        self.assertEqual(
            render_index(idx),
            f"{sha(b'a')} 0600 1 a\n{sha(b'bb')} 0755 2 b\n",
        )

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            render_index([])  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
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

    def test_hashes_files_with_modes(self) -> None:
        self.write("b.txt", b"beta\n")
        self.write("pkg/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("pkg/empty", b"")
        idx = build_index(self.root)
        self.assertEqual(
            idx.entries,
            (
                IndexEntry("b.txt", sha(b"beta\n"), 5, 0o644),
                IndexEntry("pkg/empty", sha(b""), 0, 0o644),
                IndexEntry("pkg/run.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
            ),
        )

    def test_large_file_hashed_in_chunks(self) -> None:
        data = bytes(range(256)) * 1000
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).get("big.bin").sha256, sha(data))  # type: ignore[union-attr]

    def test_ignore_globs(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/mod.pyc", b"d")
        self.write("build/out.txt", b"o")
        self.write("pkg/build/kept.txt", b"k")
        idx = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual(idx.paths(), ("keep.py", "pkg/build/kept.txt"))

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.MD", b"r")
        self.assertEqual(build_index(self.root, ignore=["*.md"]).paths(), ("README.MD",))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual(build_index(self.root).paths(), ("real",))

    def test_accepts_string_root(self) -> None:
        self.write("a", b"a")
        self.assertEqual(build_index(str(self.root)).paths(), ("a",))

    def test_deterministic(self) -> None:
        for name in ["c", "a", "b/z", "b/a"]:
            self.write(name, name.encode())
        first = build_index(self.root)
        self.assertEqual(first, build_index(self.root))
        self.assertEqual(first.paths(), ("a", "b/a", "b/z", "c"))

    def test_invalid_root(self) -> None:
        self.write("file", b"x")
        for root in [self.root / "missing", self.root / "file", 42]:
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)  # type: ignore[arg-type]

    def test_invalid_ignore(self) -> None:
        for ignore in ["*.pyc", [""], [1], None]:
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=ignore)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        empty = DigestIndex()
        diff = diff_indexes(empty, empty)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))
        idx = index(record("a", b"1"))
        self.assertTrue(diff_indexes(idx, idx).identical)

    def test_added_removed_changed(self) -> None:
        old = index(record("a", b"1"), record("b", b"2"))
        new = index(record("a", b"one"), record("c", b"3"))
        diff = diff_indexes(old, new)
        self.assertFalse(diff.identical)
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.removed, ("b",))
        self.assertEqual(diff.changed, (ContentChange("a", sha(b"1"), sha(b"one")),))
        self.assertEqual(diff.renamed, ())

    def test_mode_changes_respect_flag(self) -> None:
        old = index(record("run", b"x", 0o644))
        new = index(record("run", b"x", 0o755))
        self.assertEqual(diff_indexes(old, new).mode_changes, (ModeChange("run", 0o644, 0o755),))
        self.assertTrue(diff_indexes(old, new, check_modes=False).identical)

    def test_rename_pairing(self) -> None:
        old = index(record("old.txt", b"same"), record("gone", b"g"))
        new = index(record("new.txt", b"same"), record("fresh", b"f"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old.txt", "new.txt", sha(b"same")),))
        self.assertEqual((diff.added, diff.removed), (("fresh",), ("gone",)))

    def test_rename_detection_can_be_disabled(self) -> None:
        old = index(record("old", b"same"))
        new = index(record("new", b"same"))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("new",), ("old",), ()))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = index(record("b1", b"dup"), record("a1", b"dup"), record("c1", b"dup"))
        new = index(record("z2", b"dup"), record("y2", b"dup"))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(r.old_path, r.new_path) for r in diff.renamed], [("a1", "y2"), ("b1", "z2")]
        )
        self.assertEqual((diff.added, diff.removed), ((), ("c1",)))

    def test_rename_requires_matching_mode_when_checked(self) -> None:
        old = index(record("old", b"same", 0o644))
        new = index(record("new", b"same", 0o755))
        diff = diff_indexes(old, new)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("new",), ("old",), ()))
        relaxed = diff_indexes(old, new, check_modes=False)
        self.assertEqual(relaxed.renamed, (Rename("old", "new", sha(b"same")),))

    def test_deterministic(self) -> None:
        old = index(*(record(f"o{i}", bytes([i % 3])) for i in range(9)))
        new = index(*(record(f"n{i}", bytes([i % 4])) for i in range(9)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_invalid_arguments(self) -> None:
        idx = DigestIndex()
        with self.assertRaises(DigestIndexError):
            diff_indexes(idx, [])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(idx, idx, check_modes=1)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(idx, idx, detect_renames=None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


if __name__ == "__main__":
    unittest.main()
