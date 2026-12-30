import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_060 import (
    DigestIndexError,
    FileDigest,
    IndexDiff,
    RenamePair,
    build_index,
    canonical_bytes,
    diff_indexes,
    fingerprint,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()
A_SHA = hashlib.sha256(b"alpha\n").hexdigest()
B_SHA = hashlib.sha256(b"beta\n").hexdigest()
C_SHA = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, sha: str = A_SHA, mode: int = 0o644) -> FileDigest:
    return FileDigest(path, sha, mode)


class TestFileDigest(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = rec("src/a.py")
        self.assertEqual((record.path, record.sha256, record.mode), ("src/a.py", A_SHA, 0o644))

    def test_mode_boundaries_accepted(self) -> None:
        self.assertEqual(rec("a", mode=0).mode, 0)
        self.assertEqual(rec("a", mode=0o7777).mode, 0o7777)

    def test_mode_out_of_range_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=-1)
        with self.assertRaises(DigestIndexError):
            rec("a", mode=0o10000)

    def test_bool_mode_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode=True)

    def test_non_int_mode_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode="644")
        with self.assertRaises(TypeError):
            rec("a", mode=420.0)

    def test_huge_int_mode_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=10**400)

    def test_sha256_must_be_lowercase_hex_of_length_64(self) -> None:
        for bad in ["", "ab", A_SHA.upper(), A_SHA[:-1], A_SHA + "0", "g" * 64]:
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                FileDigest("a", bad, 0o644)

    def test_sha256_trailing_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileDigest("a", A_SHA + "\n", 0o644)

    def test_sha256_non_str_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", bytes.fromhex(A_SHA), 0o644)  # type: ignore[arg-type]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest(b"a", A_SHA, 0o644)  # type: ignore[arg-type]

    def test_invalid_paths_rejected(self) -> None:
        for bad in ["", "/abs", "a/../b", "./a", "a//b", "a/", "a\x00b", "a\\b", "a/./b", ".."]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_path_with_lone_surrogate_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("bad\udcff")

    def test_record_is_frozen(self) -> None:
        record = rec("a")
        with self.assertRaises(Exception):
            record.mode = 0o600  # type: ignore[misc]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), ())

    def test_index_is_sorted_and_hashed(self) -> None:
        self.write("z.txt", b"alpha\n")
        self.write("a/b.txt", b"beta\n")
        self.write("a.txt", b"")
        index = build_index(self.root)
        self.assertEqual([r.path for r in index], ["a.txt", "a/b.txt", "z.txt"])
        self.assertEqual(index[0].sha256, EMPTY_SHA)
        self.assertEqual(index[1].sha256, B_SHA)
        self.assertEqual(index[2].sha256, A_SHA)

    def test_accepts_pathlike_root(self) -> None:
        self.write("f", b"alpha\n")
        self.assertEqual(build_index(self.root)[0].path, "f")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_ignore_glob_on_file_name(self) -> None:
        self.write("keep.py", b"alpha\n")
        self.write("skip.pyc", b"beta\n")
        index = build_index(self.root, ignore_globs=["*.pyc"])
        self.assertEqual([r.path for r in index], ["keep.py"])

    def test_ignore_glob_on_directory_prunes_contents(self) -> None:
        self.write("build/out.o", b"alpha\n")
        self.write("build/deep/x.o", b"beta\n")
        self.write("src/build.py", b"gamma\n")
        index = build_index(self.root, ignore_globs=["build"])
        self.assertEqual([r.path for r in index], ["src/build.py"])

    def test_ignore_glob_matches_nested_path(self) -> None:
        self.write("a/cache/x", b"alpha\n")
        self.write("b/cache/y", b"beta\n")
        index = build_index(self.root, ignore_globs=("a/cache/*",))
        self.assertEqual([r.path for r in index], ["b/cache/y"])

    def test_ignore_globs_none_means_no_ignores(self) -> None:
        self.write("x", b"alpha\n")
        self.assertEqual(len(build_index(self.root, ignore_globs=None)), 1)

    def test_ignore_globs_empty_tuple_means_no_ignores(self) -> None:
        self.write("x", b"alpha\n")
        self.assertEqual(len(build_index(self.root, ignore_globs=())), 1)

    def test_ignore_globs_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore_globs="*.pyc")

    def test_ignore_globs_wrong_item_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore_globs=[b"*.pyc"])
        with self.assertRaises(TypeError):
            build_index(self.root, ignore_globs=[["*.pyc"]])

    def test_ignore_globs_non_iterable_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore_globs=5)

    def test_invalid_ignore_glob_values_rejected(self) -> None:
        for bad in ["", "/abs", "a\x00"]:
            with self.subTest(glob=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore_globs=[bad])

    def test_root_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            build_index(123)
        with self.assertRaises(TypeError):
            build_index(None)

    def test_root_empty_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("")

    def test_missing_root_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_index(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        self.write("f", b"alpha\n")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    @unittest.skipIf(os.name != "posix", "symlinks and modes are POSIX-specific")
    def test_symlinks_are_skipped(self) -> None:
        self.write("real", b"alpha\n")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual([r.path for r in build_index(self.root)], ["real"])

    @unittest.skipIf(os.name != "posix", "modes are POSIX-specific")
    def test_mode_is_recorded_as_permission_bits(self) -> None:
        self.write("run.sh", b"alpha\n")
        os.chmod(self.root / "run.sh", 0o755)
        self.assertEqual(build_index(self.root)[0].mode, stat.S_IMODE(0o755))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_empty_diff(self) -> None:
        index = (rec("a"), rec("b", B_SHA))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.is_empty)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_both_empty(self) -> None:
        self.assertTrue(diff_indexes((), ()).is_empty)

    def test_added_and_removed(self) -> None:
        diff = diff_indexes((rec("gone", B_SHA),), (rec("new", C_SHA),), detect_renames=False)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())

    def test_modified_content(self) -> None:
        diff = diff_indexes((rec("a", A_SHA),), (rec("a", B_SHA),))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())
        self.assertFalse(diff.is_empty)

    def test_mode_change_detected_when_checked(self) -> None:
        diff = diff_indexes((rec("a", mode=0o644),), (rec("a", mode=0o755),))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_unchecked(self) -> None:
        diff = diff_indexes((rec("a", mode=0o644),), (rec("a", mode=0o755),), check_mode=False)
        self.assertTrue(diff.is_empty)

    def test_content_change_takes_precedence_over_mode(self) -> None:
        diff = diff_indexes((rec("a", A_SHA, 0o644),), (rec("a", B_SHA, 0o600),))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_rename_is_paired_by_content(self) -> None:
        diff = diff_indexes((rec("old.txt", A_SHA),), (rec("new.txt", A_SHA),))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", A_SHA),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled(self) -> None:
        diff = diff_indexes((rec("old.txt", A_SHA),), (rec("new.txt", A_SHA),), detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new.txt",))
        self.assertEqual(diff.removed, ("old.txt",))

    def test_duplicate_content_pairs_in_path_order(self) -> None:
        old = (rec("a1", A_SHA), rec("a2", A_SHA))
        new = (rec("b2", A_SHA), rec("b1", A_SHA), rec("b3", A_SHA))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a1", "b1", A_SHA), RenamePair("a2", "b2", A_SHA)),
        )
        self.assertEqual(diff.added, ("b3",))
        self.assertEqual(diff.removed, ())

    def test_rename_does_not_pair_different_content(self) -> None:
        diff = diff_indexes((rec("old", A_SHA),), (rec("new", B_SHA),))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_unchanged_paths_are_not_renames(self) -> None:
        diff = diff_indexes((rec("a", A_SHA), rec("b", B_SHA)), (rec("a", A_SHA), rec("c", B_SHA)))
        self.assertEqual(diff.renamed, (RenamePair("b", "c", B_SHA),))
        self.assertEqual(diff.modified, ())

    def test_accepts_list_inputs(self) -> None:
        diff = diff_indexes([rec("a")], [rec("a", B_SHA)])
        self.assertEqual(diff.modified, ("a",))

    def test_output_is_sorted(self) -> None:
        old = (rec("z"), rec("m"))
        new = (rec("y", C_SHA), rec("b", C_SHA))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.added, ("b", "y"))
        self.assertEqual(diff.removed, ("m", "z"))

    def test_flag_types_checked(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes((), (), check_mode=1)
        with self.assertRaises(TypeError):
            diff_indexes((), (), detect_renames=None)

    def test_non_record_entries_are_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(("a",), ())
        with self.assertRaises(TypeError):
            diff_indexes((), [["a", A_SHA, 0o644]])

    def test_non_iterable_index_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(None, ())
        with self.assertRaises(TypeError):
            diff_indexes(5, ())
        with self.assertRaises(TypeError):
            diff_indexes("abc", ())
        with self.assertRaises(TypeError):
            diff_indexes({rec("a"): 1}, ())

    def test_duplicate_path_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes((rec("a"), rec("a", B_SHA)), ())


class TestCanonicalForm(unittest.TestCase):
    def test_empty_index_serializes_to_empty_bytes(self) -> None:
        self.assertEqual(canonical_bytes(()), b"")

    def test_lines_sorted_by_path_regardless_of_input_order(self) -> None:
        a = (rec("b", B_SHA, 0o600), rec("a", A_SHA, 0o755))
        b = (rec("a", A_SHA, 0o755), rec("b", B_SHA, 0o600))
        expected = f"0755 {A_SHA} a\n0600 {B_SHA} b\n".encode()
        self.assertEqual(canonical_bytes(a), expected)
        self.assertEqual(canonical_bytes(b), expected)

    def test_mode_is_zero_padded_octal(self) -> None:
        self.assertEqual(canonical_bytes((rec("a", A_SHA, 0),)), f"0000 {A_SHA} a\n".encode())

    def test_fingerprint_is_sha256_of_canonical_bytes(self) -> None:
        index = (rec("a"),)
        self.assertEqual(fingerprint(index), hashlib.sha256(canonical_bytes(index)).hexdigest())

    def test_fingerprint_is_order_independent_and_sensitive(self) -> None:
        one = (rec("a"), rec("b", B_SHA))
        two = (rec("b", B_SHA), rec("a"))
        self.assertEqual(fingerprint(one), fingerprint(two))
        self.assertNotEqual(fingerprint(one), fingerprint((rec("a"), rec("b", C_SHA))))
        self.assertNotEqual(fingerprint(one), fingerprint((rec("a", mode=0o600), rec("b", B_SHA))))

    def test_canonical_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            canonical_bytes(None)
        with self.assertRaises(TypeError):
            fingerprint(["x"])
        with self.assertRaises(DigestIndexError):
            canonical_bytes((rec("a"), rec("a")))


class TestBuildMatchesDiff(unittest.TestCase):
    def test_build_then_diff_detects_rename_and_mode(self) -> None:
        if os.name != "posix":
            self.skipTest("modes are POSIX-specific")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "old.txt").write_bytes(b"alpha\n")
            (root / "tool.sh").write_bytes(b"beta\n")
            before = build_index(root, ignore_globs=["*.log"])
            (root / "old.txt").rename(root / "new.txt")
            os.chmod(root / "tool.sh", 0o755)
            (root / "debug.log").write_bytes(b"noise\n")
            after = build_index(root, ignore_globs=["*.log"])
            diff = diff_indexes(before, after)
            self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", A_SHA),))
            self.assertEqual(diff.mode_changed, ("tool.sh",))
            self.assertEqual(diff.added, ())
            self.assertEqual(diff.removed, ())


if __name__ == "__main__":
    unittest.main()
