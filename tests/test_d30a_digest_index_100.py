import hashlib
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d30a_digest_index_100 import (
    DigestIndex,
    DigestIndexError,
    FileDigest,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    build_index_from_directory,
    diff_indexes,
    index_digest,
    index_to_text,
)

HELLO = b"hello\n"
HELLO_SHA = hashlib.sha256(HELLO).hexdigest()
WORLD = b"world\n"
WORLD_SHA = hashlib.sha256(WORLD).hexdigest()
EMPTY_SHA = hashlib.sha256(b"").hexdigest()
OTHER_CONTENT = b"other\n"


def rec(path: str, data: bytes = HELLO, executable: bool = False) -> FileRecord:
    return FileRecord(path=path, data=data, executable=executable)


def digest(path: str, sha: str = HELLO_SHA, size: int = 6, executable: bool = False) -> FileDigest:
    return FileDigest(path=path, sha256=sha, size=size, executable=executable)


class TestFileRecord(unittest.TestCase):
    def test_stores_fields(self) -> None:
        r = rec("a.txt", b"x", True)
        self.assertEqual((r.path, r.data, r.executable), ("a.txt", b"x", True))

    def test_executable_defaults_to_false(self) -> None:
        self.assertFalse(FileRecord(path="a", data=b"").executable)

    def test_bytearray_is_normalised_to_bytes(self) -> None:
        r = FileRecord(path="a", data=bytearray(b"abc"))
        self.assertIsInstance(r.data, bytes)
        self.assertEqual(r.data, b"abc")

    def test_memoryview_is_normalised_to_bytes(self) -> None:
        r = FileRecord(path="a", data=memoryview(b"abc"))
        self.assertIsInstance(r.data, bytes)

    def test_rejects_str_data(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", data="text")

    def test_rejects_none_data(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", data=None)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path=b"a", data=b"")

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="", data=b"")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="/etc/passwd", data=b"")

    def test_rejects_parent_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a/../b", data=b"")

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="./a", data=b"")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a//b", data=b"")

    def test_rejects_backslash_separator(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\\b", data=b"")

    def test_rejects_newline_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\nb", data=b"")

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\x00b", data=b"")

    def test_rejects_lone_surrogate_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\ud800", data=b"")

    def test_rejects_int_executable(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", data=b"", executable=1)

    def test_rejects_none_executable(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", data=b"", executable=None)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            rec("a").path = "b"  # type: ignore[misc]


class TestFileDigest(unittest.TestCase):
    def test_valid_entry(self) -> None:
        d = digest("a", size=0, sha=EMPTY_SHA)
        self.assertEqual(d.size, 0)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest("a", size=-1)

    def test_rejects_bool_size(self) -> None:
        with self.assertRaises(TypeError):
            digest("a", size=True)

    def test_rejects_float_size(self) -> None:
        with self.assertRaises(TypeError):
            digest("a", size=1.0)  # type: ignore[arg-type]

    def test_rejects_uppercase_sha(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest("a", sha=HELLO_SHA.upper())

    def test_rejects_short_sha(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest("a", sha="abc")

    def test_rejects_non_str_sha(self) -> None:
        with self.assertRaises(TypeError):
            digest("a", sha=bytes.fromhex(HELLO_SHA))  # type: ignore[arg-type]

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest("../escape")

    def test_rejects_non_bool_executable(self) -> None:
        with self.assertRaises(TypeError):
            digest("a", executable="x")  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def test_empty_input_gives_empty_index(self) -> None:
        index = build_index([])
        self.assertEqual(len(index), 0)
        self.assertEqual(index.entries, ())

    def test_generator_input_is_accepted(self) -> None:
        index = build_index(rec(p) for p in ["b", "a"])
        self.assertEqual([e.path for e in index.entries], ["a", "b"])

    def test_entries_sorted_by_path(self) -> None:
        index = build_index([rec("z/a"), rec("a"), rec("m.txt")])
        self.assertEqual([e.path for e in index.entries], ["a", "m.txt", "z/a"])

    def test_sha256_and_size_are_computed(self) -> None:
        entry = build_index([rec("a", HELLO)]).entries[0]
        self.assertEqual(entry.sha256, HELLO_SHA)
        self.assertEqual(entry.size, len(HELLO))

    def test_empty_file_hashes_to_empty_digest(self) -> None:
        entry = build_index([rec("empty", b"")]).entries[0]
        self.assertEqual((entry.sha256, entry.size), (EMPTY_SHA, 0))

    def test_executable_bit_is_carried(self) -> None:
        index = build_index([rec("run.sh", executable=True), rec("doc.md")])
        self.assertTrue(index.get("run.sh").executable)  # type: ignore[union-attr]
        self.assertFalse(index.get("doc.md").executable)  # type: ignore[union-attr]

    def test_order_of_input_does_not_change_digest(self) -> None:
        a = build_index([rec("x"), rec("y", WORLD)])
        b = build_index([rec("y", WORLD), rec("x")])
        self.assertEqual(index_digest(a), index_digest(b))

    def test_duplicate_path_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([rec("a"), rec("a", WORLD)])

    def test_rejects_non_record_item(self) -> None:
        with self.assertRaises(TypeError):
            build_index([("a", b"x")])  # type: ignore[list-item]

    def test_rejects_list_element_that_is_unhashable(self) -> None:
        with self.assertRaises(TypeError):
            build_index([["a", b"x"]])  # type: ignore[list-item]

    def test_rejects_single_record_not_in_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index(rec("a"))  # type: ignore[arg-type]

    def test_rejects_string_as_records(self) -> None:
        with self.assertRaises(TypeError):
            build_index("abc")  # type: ignore[arg-type]

    def test_rejects_none_records(self) -> None:
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_ignore_glob_drops_matching_file(self) -> None:
        index = build_index([rec("a.pyc"), rec("a.py")], ignore=["*.pyc"])
        self.assertEqual([e.path for e in index.entries], ["a.py"])

    def test_ignore_glob_without_slash_matches_any_depth(self) -> None:
        index = build_index([rec("pkg/sub/cache.tmp"), rec("keep.txt")], ignore=["*.tmp"])
        self.assertEqual([e.path for e in index.entries], ["keep.txt"])

    def test_ignore_glob_matches_ancestor_directory(self) -> None:
        index = build_index([rec("build/out/x.bin"), rec("src/x.py")], ignore=["build"])
        self.assertEqual([e.path for e in index.entries], ["src/x.py"])

    def test_ignore_glob_with_slash_is_anchored_to_root(self) -> None:
        index = build_index([rec("docs/a.md"), rec("pkg/docs/a.md")], ignore=["docs/*"])
        self.assertEqual([e.path for e in index.entries], ["pkg/docs/a.md"])

    def test_ignore_glob_does_not_match_partial_component(self) -> None:
        index = build_index([rec("buildings.txt")], ignore=["build"])
        self.assertEqual(len(index), 1)

    def test_ignored_duplicate_does_not_raise(self) -> None:
        index = build_index([rec("a.pyc"), rec("a.pyc", WORLD)], ignore=["*.pyc"])
        self.assertEqual(len(index), 0)

    def test_ignore_empty_tuple_ignores_nothing(self) -> None:
        self.assertEqual(len(build_index([rec("a")], ignore=())), 1)

    def test_ignore_none_ignores_nothing(self) -> None:
        self.assertEqual(len(build_index([rec("a")], ignore=None)), 1)

    def test_rejects_single_string_ignore(self) -> None:
        with self.assertRaises(TypeError):
            build_index([rec("a")], ignore="*.py")  # type: ignore[arg-type]

    def test_rejects_non_str_glob(self) -> None:
        with self.assertRaises(TypeError):
            build_index([rec("a")], ignore=[1])  # type: ignore[list-item]

    def test_rejects_empty_glob(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([rec("a")], ignore=[""])

    def test_rejects_control_char_glob(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([rec("a")], ignore=["a\nb"])


class TestIndexValidation(unittest.TestCase):
    def test_rejects_list_of_entries(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([digest("a")])  # type: ignore[arg-type]

    def test_rejects_non_digest_entry(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((("a", HELLO_SHA),))  # type: ignore[arg-type]

    def test_rejects_unsorted_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((digest("b"), digest("a")))

    def test_rejects_duplicate_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((digest("a"), digest("a")))

    def test_get_returns_none_for_missing(self) -> None:
        self.assertIsNone(DigestIndex().get("missing"))

    def test_get_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex().get("../x")

    def test_get_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex().get(None)  # type: ignore[arg-type]


class TestCanonicalText(unittest.TestCase):
    def test_empty_index_text_is_empty(self) -> None:
        self.assertEqual(index_to_text(DigestIndex()), "")

    def test_line_format(self) -> None:
        index = build_index([rec("a.txt", HELLO, executable=True)])
        self.assertEqual(index_to_text(index), f"{HELLO_SHA} x 6 a.txt\n")

    def test_non_executable_marker(self) -> None:
        index = build_index([rec("a.txt")])
        self.assertEqual(index_to_text(index), f"{HELLO_SHA} - 6 a.txt\n")

    def test_text_is_sorted(self) -> None:
        index = build_index([rec("b"), rec("a")])
        lines = index_to_text(index).splitlines()
        self.assertTrue(lines[0].endswith(" a"))
        self.assertTrue(lines[1].endswith(" b"))

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            index_to_text([])  # type: ignore[arg-type]

    def test_digest_is_sha256_of_text(self) -> None:
        index = build_index([rec("a")])
        expected = hashlib.sha256(index_to_text(index).encode()).hexdigest()
        self.assertEqual(index_digest(index), expected)

    def test_digest_is_deterministic(self) -> None:
        index = build_index([rec("a"), rec("b", WORLD)])
        self.assertEqual(index_digest(index), index_digest(index))

    def test_digest_changes_with_mode(self) -> None:
        a = build_index([rec("a")])
        b = build_index([rec("a", executable=True)])
        self.assertNotEqual(index_digest(a), index_digest(b))

    def test_digest_changes_with_content(self) -> None:
        a = build_index([rec("a", HELLO)])
        b = build_index([rec("a", WORLD)])
        self.assertNotEqual(index_digest(a), index_digest(b))

    def test_digest_of_empty_index_is_empty_text_digest(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_rejects_non_index_digest(self) -> None:
        with self.assertRaises(TypeError):
            index_digest(None)  # type: ignore[arg-type]


class TestBuildIndexFromDirectory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_empty_directory(self) -> None:
        self.assertEqual(len(build_index_from_directory(self.root)), 0)

    def test_indexes_nested_files_with_posix_paths(self) -> None:
        self._write("src/a.py", HELLO)
        self._write("README.md", WORLD)
        index = build_index_from_directory(str(self.root))
        self.assertEqual([e.path for e in index.entries], ["README.md", "src/a.py"])
        self.assertEqual(index.get("src/a.py").sha256, HELLO_SHA)  # type: ignore[union-attr]

    def test_accepts_pathlike_root(self) -> None:
        self._write("a", HELLO)
        self.assertEqual(len(build_index_from_directory(self.root)), 1)

    def test_detects_executable_bit(self) -> None:
        path = self._write("run.sh", HELLO)
        os.chmod(path, 0o755)
        self._write("plain.txt", HELLO)
        os.chmod(self.root / "plain.txt", 0o644)
        index = build_index_from_directory(self.root)
        self.assertTrue(index.get("run.sh").executable)  # type: ignore[union-attr]
        self.assertFalse(index.get("plain.txt").executable)  # type: ignore[union-attr]

    def test_ignore_globs_apply_to_relative_paths(self) -> None:
        self._write("keep.py", HELLO)
        self._write("__pycache__/x.pyc", HELLO)
        self._write("sub/junk.tmp", HELLO)
        index = build_index_from_directory(self.root, ignore=["__pycache__", "*.tmp"])
        self.assertEqual([e.path for e in index.entries], ["keep.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        self._write("real.txt", HELLO)
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("cannot create symlinks")
        index = build_index_from_directory(self.root)
        self.assertEqual([e.path for e in index.entries], ["real.txt"])

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_directory(self.root / "missing")

    def test_file_root_is_rejected(self) -> None:
        path = self._write("a", HELLO)
        with self.assertRaises(DigestIndexError):
            build_index_from_directory(path)

    def test_rejects_int_root(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_directory(3)  # type: ignore[arg-type]

    def test_rejects_string_ignore(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_directory(self.root, ignore="*.py")  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        a = build_index([rec("a"), rec("b", WORLD)])
        diff = diff_indexes(a, a)
        self.assertTrue(diff.is_clean)
        self.assertEqual(diff, IndexDiff())

    def test_two_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_path(self) -> None:
        diff = diff_indexes(DigestIndex(), build_index([rec("a")]))
        self.assertEqual(diff.added, ("a",))
        self.assertFalse(diff.is_clean)

    def test_removed_path(self) -> None:
        diff = diff_indexes(build_index([rec("a", WORLD)]), DigestIndex())
        self.assertEqual(diff.removed, ("a",))

    def test_modified_content(self) -> None:
        diff = diff_indexes(build_index([rec("a", HELLO)]), build_index([rec("a", WORLD)]))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_mode_change_is_reported(self) -> None:
        diff = diff_indexes(build_index([rec("a")]), build_index([rec("a", executable=True)]))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_check_mode_false(self) -> None:
        diff = diff_indexes(
            build_index([rec("a")]), build_index([rec("a", executable=True)]), check_mode=False
        )
        self.assertTrue(diff.is_clean)

    def test_content_change_still_reported_when_check_mode_false(self) -> None:
        diff = diff_indexes(
            build_index([rec("a", HELLO)]), build_index([rec("a", WORLD, True)]), check_mode=False
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_rename_is_paired_by_digest(self) -> None:
        diff = diff_indexes(build_index([rec("old.txt")]), build_index([rec("new.txt")]))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", HELLO_SHA),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_different_content_is_not_paired(self) -> None:
        diff = diff_indexes(build_index([rec("old", HELLO)]), build_index([rec("new", WORLD)]))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_duplicate_content_pairs_each_file_once_in_path_order(self) -> None:
        old = build_index([rec("o1"), rec("o2")])
        new = build_index([rec("n1"), rec("n2"), rec("n3")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("o1", "n1", HELLO_SHA), RenamePair("o2", "n2", HELLO_SHA)),
        )
        self.assertEqual(diff.added, ("n3",))
        self.assertEqual(diff.removed, ())

    def test_rename_does_not_pair_with_modified_path(self) -> None:
        old = build_index([rec("a", HELLO), rec("b", WORLD)])
        new = build_index([rec("a", WORLD), rec("c", HELLO)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.removed, ("b",))

    def test_results_are_sorted_by_path(self) -> None:
        diff = diff_indexes(
            build_index([rec("z", HELLO), rec("y", WORLD)]),
            build_index([rec("q", WORLD), rec("b", HELLO), rec("a", OTHER_CONTENT)]),
        )
        self.assertEqual(
            diff.renamed,
            (RenamePair("y", "q", WORLD_SHA), RenamePair("z", "b", HELLO_SHA)),
        )
        self.assertEqual(diff.added, ("a",))
        self.assertEqual(diff.removed, ())

    def test_rejects_non_index_old(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]

    def test_rejects_non_index_new(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_rejects_non_bool_check_mode(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), check_mode=0)  # type: ignore[arg-type]

    def test_rejects_none_check_mode(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), check_mode=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
