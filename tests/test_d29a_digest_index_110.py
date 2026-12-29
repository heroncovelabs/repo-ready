import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_110 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_digest_index,
    diff_indexes,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, digest: str = H_A, executable: bool = False) -> FileRecord:
    return FileRecord(path, digest, executable)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"alpha\n", executable: bool = False) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(0o755 if executable else 0o644)
        return path


class TestFileRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = FileRecord("a/b.txt", H_A, True)
        self.assertEqual((r.path, r.sha256, r.executable), ("a/b.txt", H_A, True))

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec("a").path = "b"  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(b"a", H_A, False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileRecord(["a"], H_A, False)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("", H_A, False)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("/etc/passwd", H_A, False)

    def test_dot_and_dotdot_segments_rejected(self) -> None:
        for bad in ("../a", "a/../b", "./a", "a/./b", "a//b", "a/"):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                FileRecord(bad, H_A, False)

    def test_backslash_and_nul_rejected(self) -> None:
        for bad in ("a\\b", "a\x00b"):
            with self.subTest(path=repr(bad)), self.assertRaises(DigestIndexError):
                FileRecord(bad, H_A, False)

    def test_digest_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", None, False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileRecord("a", bytes.fromhex(H_A), False)  # type: ignore[arg-type]

    def test_digest_must_be_64_lowercase_hex(self) -> None:
        for bad in ("", "abc", H_A.upper(), H_A[:-1], H_A + "0", "g" * 64):
            with self.subTest(digest=bad), self.assertRaises(DigestIndexError):
                FileRecord("a", bad, False)

    def test_executable_must_be_bool(self) -> None:
        for bad in (0, 1, None, "yes"):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                FileRecord("a", H_A, bad)  # type: ignore[arg-type]


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.records, ())
        self.assertEqual(index.paths, ())
        self.assertIsNone(index.get("a"))

    def test_records_sorted_canonically(self) -> None:
        index = DigestIndex([rec("b"), rec("a/z"), rec("a")])
        self.assertEqual(index.paths, ("a", "a/z", "b"))
        self.assertIsInstance(index.records, tuple)

    def test_same_records_any_order_equal(self) -> None:
        one = DigestIndex([rec("x"), rec("y", H_B)])
        two = DigestIndex((rec("y", H_B), rec("x")))
        self.assertEqual(one, two)

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([rec("a"), rec("a", H_B)])

    def test_records_must_be_list_or_tuple(self) -> None:
        for bad in (None, {}, "ab", rec("a"), frozenset()):
            with self.subTest(value=type(bad).__name__), self.assertRaises(TypeError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_each_record_must_be_file_record(self) -> None:
        for bad in (("a", H_A, False), None, {"path": "a"}, [rec("a")]):
            with self.subTest(value=type(bad).__name__), self.assertRaises(TypeError):
                DigestIndex([bad])  # type: ignore[list-item]

    def test_get_returns_record(self) -> None:
        index = DigestIndex([rec("a"), rec("b", H_B)])
        self.assertEqual(index.get("b"), rec("b", H_B))
        self.assertIsNone(index.get("c"))

    def test_get_validates_path(self) -> None:
        index = DigestIndex([rec("a")])
        with self.assertRaises(TypeError):
            index.get(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            index.get("../a")

    def test_index_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DigestIndex().records = ()  # type: ignore[misc]


class TestBuildDigestIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_digest_index(self.root), DigestIndex())

    def test_indexes_files_with_sha256(self) -> None:
        self.put("pkg/a.txt", b"alpha\n")
        self.put("b.txt", b"beta\n")
        index = build_digest_index(self.root)
        self.assertEqual(index.paths, ("b.txt", "pkg/a.txt"))
        self.assertEqual(index.get("pkg/a.txt"), rec("pkg/a.txt", H_A))
        self.assertEqual(index.get("b.txt"), rec("b.txt", H_B))

    def test_empty_file_digest(self) -> None:
        self.put("empty", b"")
        empty = hashlib.sha256(b"").hexdigest()
        self.assertEqual(build_digest_index(self.root).get("empty"), rec("empty", empty))

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.put("big", data)
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(build_digest_index(self.root).get("big"), rec("big", digest))

    def test_executable_bit_recorded(self) -> None:
        self.put("run.sh", executable=True)
        self.put("data.txt", executable=False)
        index = build_digest_index(self.root)
        self.assertTrue(index.get("run.sh").executable)  # type: ignore[union-attr]
        self.assertFalse(index.get("data.txt").executable)  # type: ignore[union-attr]

    def test_ignore_basename_glob_at_any_depth(self) -> None:
        self.put("a.pyc")
        self.put("sub/b.pyc")
        self.put("sub/c.py")
        index = build_digest_index(self.root, ignore=("*.pyc",))
        self.assertEqual(index.paths, ("sub/c.py",))

    def test_ignore_path_glob(self) -> None:
        self.put("docs/x.md")
        self.put("docs/deep/y.md")
        self.put("keep.md")
        index = build_digest_index(self.root, ignore=("docs/*",))
        self.assertEqual(index.paths, ("keep.md",))

    def test_ignore_directory_prunes_subtree(self) -> None:
        self.put("node_modules/pkg/index.js")
        self.put("src/index.js")
        index = build_digest_index(self.root, ignore=("node_modules",))
        self.assertEqual(index.paths, ("src/index.js",))

    def test_ignore_is_case_sensitive(self) -> None:
        self.put("A.TXT")
        self.assertEqual(
            build_digest_index(self.root, ignore=("*.txt",)).paths, ("A.TXT",)
        )
        self.assertEqual(build_digest_index(self.root, ignore=("*.TXT",)).paths, ())

    def test_ignore_list_accepted(self) -> None:
        self.put("a.log")
        self.put("a.txt")
        index = build_digest_index(self.root, ignore=["*.log"])
        self.assertEqual(index.paths, ("a.txt",))

    def test_ignore_default_keeps_everything(self) -> None:
        self.put(".hidden")
        self.assertEqual(build_digest_index(self.root).paths, (".hidden",))

    def test_root_accepts_str_and_pathlike(self) -> None:
        self.put("a")
        self.assertEqual(
            build_digest_index(str(self.root)), build_digest_index(self.root)
        )

    def test_root_missing_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        self.put("file")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root / "file")

    def test_root_wrong_type_rejected(self) -> None:
        for bad in (None, 3, b"bytes-path", ["x"]):
            with self.subTest(value=repr(bad)), self.assertRaises(TypeError):
                build_digest_index(bad)  # type: ignore[arg-type]

    def test_ignore_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_digest_index(self.root, ignore=None)  # type: ignore[arg-type]

    def test_ignore_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_digest_index(self.root, ignore="*.txt")  # type: ignore[arg-type]

    def test_ignore_entries_validated(self) -> None:
        for bad in ((1,), (None,), ("",), ("a\x00",)):
            with self.subTest(value=repr(bad)), self.assertRaises((TypeError, DigestIndexError)):
                build_digest_index(self.root, ignore=bad)  # type: ignore[arg-type]

    def test_ignore_empty_string_is_error_not_empty_list(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root, ignore=("",))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_recorded_not_followed(self) -> None:
        self.put("real.txt", b"alpha\n")
        os.symlink("real.txt", self.root / "link")
        index = build_digest_index(self.root)
        link = index.get("link")
        self.assertIsNotNone(link)
        self.assertEqual(link.sha256, hashlib.sha256(b"real.txt").hexdigest())  # type: ignore[union-attr]
        self.assertEqual(index.get("real.txt"), rec("real.txt", H_A))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_to_directory_not_descended(self) -> None:
        self.put("dir/inner.txt")
        os.symlink("dir", self.root / "alias")
        index = build_digest_index(self.root)
        self.assertEqual(index.paths, ("alias", "dir/inner.txt"))

    def test_output_is_deterministic(self) -> None:
        for name in ("c", "a/b", "a/a", "b"):
            self.put(name, name.encode())
        self.assertEqual(build_digest_index(self.root), build_digest_index(self.root))


class TestDiffIndexes(unittest.TestCase):
    def test_identical(self) -> None:
        index = DigestIndex([rec("a"), rec("b", H_B, True)])
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff())

    def test_empty_indexes_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex([rec("a")]))
        self.assertEqual(diff.added, ("a",))
        self.assertFalse(diff.identical)

    def test_removed(self) -> None:
        diff = diff_indexes(DigestIndex([rec("a")]), DigestIndex())
        self.assertEqual(diff.removed, ("a",))
        self.assertFalse(diff.identical)

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex([rec("a", H_A)]), DigestIndex([rec("a", H_B)]))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.renamed, ())

    def test_mode_changed_only(self) -> None:
        diff = diff_indexes(
            DigestIndex([rec("a", H_A, False)]), DigestIndex([rec("a", H_A, True)])
        )
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_content_and_mode_change_reported_as_modified(self) -> None:
        diff = diff_indexes(
            DigestIndex([rec("a", H_A, False)]), DigestIndex([rec("a", H_B, True)])
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_rename_paired_by_digest(self) -> None:
        old = DigestIndex([rec("old.txt", H_A)])
        new = DigestIndex([rec("new.txt", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())
        self.assertFalse(diff.identical)

    def test_rename_requires_same_executable_bit(self) -> None:
        old = DigestIndex([rec("a", H_A, False)])
        new = DigestIndex([rec("b", H_A, True)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex([rec("z1", H_A), rec("z2", H_A)])
        new = DigestIndex([rec("y1", H_A), rec("y2", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("z1", "y1", H_A), RenamePair("z2", "y2", H_A)),
        )

    def test_extra_duplicates_stay_added_and_removed(self) -> None:
        old = DigestIndex([rec("a", H_A)])
        new = DigestIndex([rec("b", H_A), rec("c", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H_A),))
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.removed, ())

    def test_pairing_is_independent_of_input_order(self) -> None:
        old = DigestIndex([rec("z1", H_A), rec("z2", H_A)])
        new = DigestIndex([rec("y2", H_A), rec("y1", H_A)])
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        self.assertEqual(diff_indexes(old, new).renamed[0].new_path, "y1")

    def test_mixed_changes(self) -> None:
        old = DigestIndex(
            [rec("keep"), rec("edit", H_A), rec("gone", H_B), rec("moved", H_C)]
        )
        new = DigestIndex(
            [rec("keep"), rec("edit", H_B), rec("fresh", H_A), rec("renamed", H_C)]
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.renamed, (RenamePair("moved", "renamed", H_C),))
        self.assertEqual(diff.mode_changed, ())

    def test_tuples_are_sorted(self) -> None:
        old = DigestIndex([rec("m", H_A), rec("a", H_B)])
        new = DigestIndex([rec("z", H_C), rec("b", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("z",))
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.renamed, (RenamePair("m", "b", H_A),))

    def test_diff_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            IndexDiff().added = ("x",)  # type: ignore[misc]

    def test_inputs_must_be_digest_index(self) -> None:
        index = DigestIndex()
        with self.assertRaises(TypeError):
            diff_indexes(None, index)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, [rec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes({}, index)  # type: ignore[arg-type]


class TestEndToEnd(TempTreeCase):
    def test_build_and_diff_detects_rename_and_mode(self) -> None:
        self.put("old/tool", b"#!/bin/sh\n", executable=False)
        self.put("README.md", b"alpha\n")
        before = build_digest_index(self.root, ignore=("*.pyc",))

        (self.root / "old").rename(self.root / "new")
        (self.root / "new" / "tool").chmod(0o755)
        self.put("cache.pyc")
        after = build_digest_index(self.root, ignore=("*.pyc",))

        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.added, ("new/tool",))
        self.assertEqual(diff.removed, ("old/tool",))
        self.assertEqual(diff.modified, ())

    def test_identical_trees_produce_identical_diff(self) -> None:
        self.put("a.txt", b"alpha\n")
        self.put("b.txt", b"beta\n", executable=True)
        first = build_digest_index(self.root)
        second = build_digest_index(self.root)
        self.assertTrue(diff_indexes(first, second).identical)


if __name__ == "__main__":
    unittest.main()
