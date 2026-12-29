"""Deterministic unit tests for repo_ready.d29a_digest_index_080."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_080 import (
    DigestIndexError,
    FileIndex,
    IndexEntry,
    ModeChange,
    ModifiedFile,
    RenamePair,
    build_index,
    diff_indexes,
)

H_A = hashlib.sha256(b"a").hexdigest()
H_B = hashlib.sha256(b"b").hexdigest()
H_C = hashlib.sha256(b"c").hexdigest()


def E(path: str, sha: str = H_A, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha, mode=mode)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = E("src/a.py", H_A, 0o755)
        self.assertEqual((e.path, e.sha256, e.mode), ("src/a.py", H_A, 0o755))

    def test_mode_boundaries_accepted(self) -> None:
        self.assertEqual(E("a", mode=0).mode, 0)
        self.assertEqual(E("a", mode=0o7777).mode, 0o7777)

    def test_mode_above_maximum_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", mode=0o10000)

    def test_negative_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", mode=-1)

    def test_bool_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", mode=True)

    def test_float_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", mode=420.0)

    def test_huge_int_mode_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", mode=10**400)

    def test_uppercase_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", sha=H_A.upper())

    def test_short_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", sha=H_A[:-1])

    def test_non_str_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", sha=b"x" * 64)  # type: ignore[arg-type]

    def test_list_digest_rejected_without_hashing(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a", sha=[H_A])  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("")

    def test_non_str_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            IndexEntry(path=["a"], sha256=H_A, mode=0o644)  # type: ignore[arg-type]

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("/etc/passwd")

    def test_parent_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a/../b")

    def test_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("./a")

    def test_empty_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a//b")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a\\b")

    def test_nul_byte_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            E("a\x00b")


class TestFileIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = FileIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.as_mapping(), {})

    def test_entries_sorted_by_path(self) -> None:
        idx = FileIndex((E("b"), E("a/z"), E("a")))
        self.assertEqual([e.path for e in idx.entries], ["a", "a/z", "b"])

    def test_list_input_accepted_and_normalized_to_tuple(self) -> None:
        idx = FileIndex([E("b"), E("a")])
        self.assertIsInstance(idx.entries, tuple)

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileIndex((E("a"), E("a", sha=H_B)))

    def test_non_entry_item_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileIndex((E("a"), ("b", H_B, 0o644)))  # type: ignore[arg-type]

    def test_unhashable_item_rejected_cleanly(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileIndex(([1, 2],))  # type: ignore[arg-type]

    def test_entries_must_be_sequence(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileIndex("abc")  # type: ignore[arg-type]

    def test_entries_none_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileIndex(None)  # type: ignore[arg-type]

    def test_as_mapping(self) -> None:
        idx = FileIndex((E("a"), E("b", sha=H_B)))
        self.assertEqual(set(idx.as_mapping()), {"a", "b"})
        self.assertEqual(idx.as_mapping()["b"].sha256, H_B)


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes = b"a", mode: int | None = None) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if mode is not None:
            os.chmod(p, mode)

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(len(build_index(self.root)), 0)

    def test_records_digest_and_relative_posix_path(self) -> None:
        self.write("pkg/mod.py", b"a")
        idx = build_index(str(self.root))
        self.assertEqual(len(idx), 1)
        e = idx.entries[0]
        self.assertEqual(e.path, "pkg/mod.py")
        self.assertEqual(e.sha256, H_A)

    def test_accepts_pathlike_root(self) -> None:
        self.write("x.txt", b"a")
        self.assertEqual(build_index(self.root).entries[0].path, "x.txt")

    def test_mode_is_permission_bits(self) -> None:
        self.write("run.sh", b"a", 0o755)
        self.assertEqual(build_index(self.root).entries[0].mode, 0o755)

    def test_empty_file_hashed(self) -> None:
        self.write("empty", b"")
        e = build_index(self.root).entries[0]
        self.assertEqual(e.sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"z" * (3 * (1 << 16) + 7)
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).entries[0].sha256, hashlib.sha256(data).hexdigest())

    def test_output_is_sorted_regardless_of_creation_order(self) -> None:
        for name in ("z.txt", "a/b.txt", "m.txt"):
            self.write(name)
        paths = [e.path for e in build_index(self.root).entries]
        self.assertEqual(paths, ["a/b.txt", "m.txt", "z.txt"])

    def test_ignore_by_basename_glob(self) -> None:
        self.write("keep.py")
        self.write("cache/junk.pyc")
        self.write("deep/x.pyc")
        paths = [e.path for e in build_index(self.root, ignore=["*.pyc"]).entries]
        self.assertEqual(paths, ["keep.py"])

    def test_ignore_by_full_relative_path_glob(self) -> None:
        self.write("build/out.txt")
        self.write("src/out.txt")
        paths = [e.path for e in build_index(self.root, ignore=("build/*",)).entries]
        self.assertEqual(paths, ["src/out.txt"])

    def test_ignore_none_means_no_ignores(self) -> None:
        self.write("a.pyc")
        self.assertEqual(len(build_index(self.root, ignore=None)), 1)

    def test_ignore_empty_list_means_no_ignores(self) -> None:
        self.write("a.pyc")
        self.assertEqual(len(build_index(self.root, ignore=[])), 1)

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md")
        self.assertEqual(len(build_index(self.root, ignore=["*.MD"])), 1)

    def test_ignore_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_ignore_bytes_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=b"*.pyc")  # type: ignore[arg-type]

    def test_ignore_non_str_item_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[["*.pyc"]])  # type: ignore[list-item]

    def test_ignore_empty_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_wrong_container_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=42)  # type: ignore[arg-type]

    def test_root_missing_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "nope")

    def test_root_file_rejected(self) -> None:
        self.write("f.txt")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f.txt")

    def test_root_wrong_type_rejected(self) -> None:
        for bad in (None, 3, b"/tmp", ["/tmp"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(bad)  # type: ignore[arg-type]

    def test_root_bool_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(True)  # type: ignore[arg-type]

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        self.write("real.txt")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlink")
        paths = [e.path for e in build_index(self.root).entries]
        self.assertEqual(paths, ["real.txt"])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        idx = FileIndex((E("a"), E("b", sha=H_B)))
        diff = diff_indexes(idx, idx)
        self.assertTrue(diff.is_clean)
        self.assertEqual(diff.renamed, ())

    def test_two_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(FileIndex(), FileIndex()).is_clean)

    def test_added_and_removed(self) -> None:
        old = FileIndex((E("gone", sha=H_B),))
        new = FileIndex((E("fresh", sha=H_C),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        old = FileIndex((E("a", sha=H_A),))
        new = FileIndex((E("a", sha=H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, (ModifiedFile("a", H_A, H_B),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_mode_change_reported_when_checked(self) -> None:
        old = FileIndex((E("a", mode=0o644),))
        new = FileIndex((E("a", mode=0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_check_mode_false(self) -> None:
        old = FileIndex((E("a", mode=0o644),))
        new = FileIndex((E("a", mode=0o755),))
        diff = diff_indexes(old, new, check_mode=False)
        self.assertTrue(diff.is_clean)

    def test_content_and_mode_change_reported_in_both(self) -> None:
        old = FileIndex((E("a", sha=H_A, mode=0o644),))
        new = FileIndex((E("a", sha=H_B, mode=0o600),))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(len(diff.mode_changed), 1)

    def test_rename_detected_by_identical_digest(self) -> None:
        old = FileIndex((E("old/name.py", sha=H_A),))
        new = FileIndex((E("new/name.py", sha=H_A),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.py", "new/name.py", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_not_paired_when_mode_differs_and_checked(self) -> None:
        old = FileIndex((E("x", sha=H_A, mode=0o644),))
        new = FileIndex((E("y", sha=H_A, mode=0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("y",))
        self.assertEqual(diff.removed, ("x",))

    def test_rename_paired_across_mode_difference_when_mode_unchecked(self) -> None:
        old = FileIndex((E("x", sha=H_A, mode=0o644),))
        new = FileIndex((E("y", sha=H_A, mode=0o755),))
        diff = diff_indexes(old, new, check_mode=False)
        self.assertEqual(diff.renamed, (RenamePair("x", "y", H_A),))

    def test_rename_pairing_is_one_to_one_in_sorted_order(self) -> None:
        old = FileIndex((E("r2", sha=H_A), E("r1", sha=H_A)))
        new = FileIndex((E("n2", sha=H_A), E("n1", sha=H_A), E("n3", sha=H_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("r1", "n1", H_A), RenamePair("r2", "n2", H_A)),
        )
        self.assertEqual(diff.added, ("n3",))
        self.assertEqual(diff.removed, ())

    def test_rename_alone_is_not_clean(self) -> None:
        diff = diff_indexes(FileIndex((E("a"),)), FileIndex((E("b"),)))
        self.assertEqual(len(diff.renamed), 1)
        self.assertFalse(diff.is_clean)

    def test_renamed_file_not_double_counted_as_modified(self) -> None:
        old = FileIndex((E("a", sha=H_A), E("b", sha=H_B)))
        new = FileIndex((E("c", sha=H_A), E("b", sha=H_B)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "c", H_A),))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.added, ())

    def test_diff_is_deterministic(self) -> None:
        old = FileIndex((E("b", sha=H_A), E("a", sha=H_B), E("q", sha=H_C)))
        new = FileIndex((E("z", sha=H_C), E("c", sha=H_A), E("a", sha=H_C)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_non_index_old_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([E("a")], FileIndex())  # type: ignore[arg-type]

    def test_non_index_new_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(FileIndex(), None)  # type: ignore[arg-type]

    def test_non_bool_check_mode_rejected(self) -> None:
        for bad in (1, 0, None, "yes"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_indexes(FileIndex(), FileIndex(), check_mode=bad)  # type: ignore[arg-type]


class TestEndToEnd(unittest.TestCase):
    def test_build_then_diff_real_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "old"
            root.mkdir()
            (root / "keep.txt").write_bytes(b"a")
            (root / "moved.txt").write_bytes(b"b")
            (root / "ignored.pyc").write_bytes(b"c")
            old = build_index(root, ignore=["*.pyc"])

            new_root = Path(td) / "new"
            new_root.mkdir()
            (new_root / "keep.txt").write_bytes(b"a")
            (new_root / "renamed.txt").write_bytes(b"b")
            new = build_index(new_root, ignore=["*.pyc"])

            diff = diff_indexes(old, new)
            self.assertEqual(diff.renamed, (RenamePair("moved.txt", "renamed.txt", H_B),))
            self.assertFalse(diff.is_clean)
            self.assertEqual(diff.modified, ())


if __name__ == "__main__":
    unittest.main()
