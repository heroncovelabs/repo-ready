import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_210 import (
    DigestDiff,
    DigestIndex,
    DigestIndexError,
    FileRecord,
    RenamePair,
    build_index,
    diff_indexes,
    index_digest,
    index_from_records,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, sha: str = H_A, size: int = 6, mode: int = 0o644) -> FileRecord:
    return FileRecord(path=path, sha256=sha, size=size, mode=mode)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"alpha\n", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestFileRecord(unittest.TestCase):
    def test_valid_record_is_stored(self) -> None:
        r = rec("pkg/a.txt")
        self.assertEqual((r.path, r.sha256, r.size, r.mode), ("pkg/a.txt", H_A, 6, 0o644))

    def test_zero_size_and_mode_bounds_are_accepted(self) -> None:
        rec("a", size=0, mode=0)
        rec("a", size=0, mode=0o7777)

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_dot_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a/../b")

    def test_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a/./b")

    def test_empty_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a//b")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\\b")

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\x00b")

    def test_unencodable_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("bad\udcff")

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path=b"a", sha256=H_A, size=0, mode=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileRecord(path=["a"], sha256=H_A, size=0, mode=0)  # type: ignore[arg-type]

    def test_sha_wrong_length_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", sha256=H_A[:-1], size=0, mode=0)

    def test_sha_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", sha256=H_A.upper(), size=0, mode=0)

    def test_sha_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", sha256="g" * 64, size=0, mode=0)

    def test_sha_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", sha256=bytes.fromhex(H_A), size=0, mode=0)  # type: ignore[arg-type]

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", size=-1)

    def test_float_size_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", size=1.0)  # type: ignore[arg-type]

    def test_bool_size_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", size=True)  # type: ignore[arg-type]

    def test_huge_size_is_accepted_without_overflow(self) -> None:
        r = rec("a", size=10**400)
        self.assertEqual(r.size, 10**400)

    def test_huge_mode_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=10**400)

    def test_mode_above_limit_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=0o10000)

    def test_negative_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=-1)

    def test_mode_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode="0644")  # type: ignore[arg-type]

    def test_bool_mode_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode=False)  # type: ignore[arg-type]


class TestDigestIndexConstruction(unittest.TestCase):
    def test_default_is_empty(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.paths(), ())

    def test_entries_are_sorted_by_path(self) -> None:
        idx = DigestIndex((rec("b"), rec("a/z"), rec("a")))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))

    def test_order_of_input_does_not_change_equality(self) -> None:
        self.assertEqual(DigestIndex((rec("a"), rec("b"))), DigestIndex((rec("b"), rec("a"))))

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", sha=H_B)))

    def test_non_record_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((rec("a"), ("b", H_A, 6, 0o644)))  # type: ignore[arg-type]

    def test_entries_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(5)  # type: ignore[arg-type]

    def test_entries_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex("abc")  # type: ignore[arg-type]

    def test_get_returns_record_or_none(self) -> None:
        idx = DigestIndex((rec("a"),))
        self.assertEqual(idx.get("a"), rec("a"))
        self.assertIsNone(idx.get("missing"))

    def test_get_validates_path(self) -> None:
        idx = DigestIndex((rec("a"),))
        with self.assertRaises(DigestIndexError):
            idx.get("../a")
        with self.assertRaises(TypeError):
            idx.get(None)  # type: ignore[arg-type]

    def test_index_from_records_validates_and_sorts(self) -> None:
        idx = index_from_records(iter([rec("b"), rec("a")]))
        self.assertEqual(idx.paths(), ("a", "b"))

    def test_index_from_records_rejects_mapping(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records({"a": rec("a")})  # type: ignore[arg-type]

    def test_index_from_records_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records("abc")  # type: ignore[arg-type]

    def test_index_from_records_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records(3)  # type: ignore[arg-type]

    def test_index_from_records_rejects_wrong_element(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records([[rec("a")]])  # type: ignore[list-item]

    def test_index_from_records_rejects_duplicates(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([rec("a"), rec("a")])


class TestBuildIndex(TempTree):
    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_regular_files_with_sha256_size_and_mode(self) -> None:
        self.write("pkg/a.txt", b"alpha\n", mode=0o600)
        idx = build_index(str(self.root))
        self.assertEqual(idx.paths(), ("pkg/a.txt",))
        r = idx.get("pkg/a.txt")
        self.assertIsNotNone(r)
        assert r is not None
        self.assertEqual(r.sha256, H_A)
        self.assertEqual(r.size, 6)
        self.assertEqual(r.mode, 0o600)

    def test_accepts_pathlike_root(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_index(self.root).paths(), ("a.txt",))

    def test_top_level_file_has_no_directory_prefix(self) -> None:
        self.write("top.txt")
        self.assertEqual(build_index(self.root).paths(), ("top.txt",))

    def test_nested_paths_use_forward_slashes(self) -> None:
        self.write("x/y/z.txt")
        self.assertEqual(build_index(self.root).paths(), ("x/y/z.txt",))

    def test_empty_file_has_zero_size_and_empty_digest(self) -> None:
        self.write("empty", b"")
        r = build_index(self.root).get("empty")
        assert r is not None
        self.assertEqual(r.size, 0)
        self.assertEqual(r.sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.write("big.bin", data)
        r = build_index(self.root).get("big.bin")
        assert r is not None
        self.assertEqual(r.size, len(data))
        self.assertEqual(r.sha256, hashlib.sha256(data).hexdigest())

    def test_output_is_deterministic_across_runs(self) -> None:
        for name in ("c", "a/b", "a/a", "b"):
            self.write(name)
        self.assertEqual(build_index(self.root), build_index(self.root))
        self.assertEqual(build_index(self.root).paths(), ("a/a", "a/b", "b", "c"))

    def test_ignore_glob_on_file_name(self) -> None:
        self.write("keep.txt")
        self.write("skip.pyc")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("keep.txt",))

    def test_ignore_glob_on_nested_path(self) -> None:
        self.write("src/a.py")
        self.write("src/cache/b.py")
        idx = build_index(self.root, ignore=["src/cache/*"])
        self.assertEqual(idx.paths(), ("src/a.py",))

    def test_ignore_directory_prunes_subtree(self) -> None:
        self.write("build/out/x.bin")
        self.write("build/y.bin")
        self.write("keep.txt")
        self.assertEqual(build_index(self.root, ignore=["build"]).paths(), ("keep.txt",))

    def test_ignore_matches_exact_file_path(self) -> None:
        self.write("a.txt")
        self.write("b.txt")
        self.assertEqual(build_index(self.root, ignore=("a.txt",)).paths(), ("b.txt",))

    def test_ignore_of_top_name_does_not_hide_nested_same_name(self) -> None:
        self.write("build")
        self.write("sub/build")
        self.assertEqual(build_index(self.root, ignore=["build"]).paths(), ("sub/build",))

    def test_ignore_accepts_empty_sequence(self) -> None:
        self.write("a")
        self.assertEqual(build_index(self.root, ignore=()).paths(), ("a",))

    def test_ignore_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]

    def test_ignore_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_ignore_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=3)  # type: ignore[arg-type]

    def test_ignore_empty_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_nul_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\x00"])

    def test_root_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            build_index(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "does-not-exist")

    def test_root_that_is_a_file_rejected(self) -> None:
        f = self.write("f.txt")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        target = self.write("real.txt")
        try:
            os.symlink(target, self.root / "link.txt")
            os.symlink(self.root / "sub", self.root / "linkdir")
        except (OSError, NotImplementedError):
            self.skipTest("cannot create symlinks here")
        self.write("sub/inner.txt")
        self.assertEqual(build_index(self.root).paths(), ("real.txt", "sub/inner.txt"))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        idx = DigestIndex((rec("a"), rec("b")))
        diff = diff_indexes(idx, idx)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, DigestDiff())

    def test_two_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((rec("gone"),))
        new = DigestIndex((rec("fresh", sha=H_B),))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertFalse(diff.identical)

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a"),)), DigestIndex((rec("a", sha=H_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added + diff.removed + diff.mode_changed, ())

    def test_modified_size_only(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a"),)), DigestIndex((rec("a", size=7),)))
        self.assertEqual(diff.modified, ("a",))

    def test_mode_change_detected(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a"),)), DigestIndex((rec("a", mode=0o755),)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_content_and_mode_change_reported_separately(self) -> None:
        diff = diff_indexes(
            DigestIndex((rec("a"),)), DigestIndex((rec("a", sha=H_B, mode=0o600),))
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_is_paired_by_digest(self) -> None:
        old = DigestIndex((rec("old/name.txt", sha=H_A),))
        new = DigestIndex((rec("new/name.txt", sha=H_A),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renames, (RenamePair("old/name.txt", "new/name.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled_reports_add_and_remove(self) -> None:
        old = DigestIndex((rec("x", sha=H_A),))
        new = DigestIndex((rec("y", sha=H_A),))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.renames, ())
        self.assertEqual(diff.removed, ("x",))
        self.assertEqual(diff.added, ("y",))

    def test_rename_requires_same_digest(self) -> None:
        old = DigestIndex((rec("x", sha=H_A),))
        new = DigestIndex((rec("y", sha=H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renames, ())
        self.assertEqual(diff.removed, ("x",))
        self.assertEqual(diff.added, ("y",))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex((rec("b", sha=H_A), rec("a", sha=H_A)))
        new = DigestIndex((rec("d", sha=H_A), rec("c", sha=H_A), rec("e", sha=H_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renames,
            (RenamePair("a", "c", H_A), RenamePair("b", "d", H_A)),
        )
        self.assertEqual(diff.added, ("e",))
        self.assertEqual(diff.removed, ())

    def test_rename_pairs_are_deterministic(self) -> None:
        old = DigestIndex((rec("p", sha=H_A), rec("q", sha=H_B)))
        new = DigestIndex((rec("r", sha=H_B), rec("s", sha=H_A)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        self.assertEqual(
            diff_indexes(old, new).renames,
            (RenamePair("p", "s", H_A), RenamePair("q", "r", H_B)),
        )

    def test_common_path_is_not_treated_as_rename(self) -> None:
        old = DigestIndex((rec("a", sha=H_A), rec("b", sha=H_B)))
        new = DigestIndex((rec("a", sha=H_A), rec("b", sha=H_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("b",))
        self.assertEqual(diff.renames, ())

    def test_diff_against_empty_lists_everything_as_added(self) -> None:
        new = DigestIndex((rec("a"), rec("b", sha=H_C)))
        diff = diff_indexes(DigestIndex(), new)
        self.assertEqual(diff.added, ("a", "b"))

    def test_results_are_sorted(self) -> None:
        old = DigestIndex((rec("z", sha=H_A), rec("m", sha=H_B)))
        new = DigestIndex((rec("y", sha=H_C), rec("n", sha=H_C)))
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.added, ("n", "y"))
        self.assertEqual(diff.removed, ("m", "z"))

    def test_old_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([rec("a")], DigestIndex())  # type: ignore[arg-type]

    def test_new_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_detect_renames_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), detect_renames=1)  # type: ignore[arg-type]


class TestIndexDigest(unittest.TestCase):
    def test_empty_index_digest_is_sha256_of_empty_text(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_digest_is_order_independent(self) -> None:
        a = index_from_records([rec("a"), rec("b", sha=H_B)])
        b = index_from_records([rec("b", sha=H_B), rec("a")])
        self.assertEqual(index_digest(a), index_digest(b))

    def test_digest_matches_canonical_text(self) -> None:
        idx = index_from_records([rec("a", mode=0o755)])
        text = f"a\t0755\t6\t{H_A}\n"
        self.assertEqual(index_digest(idx), hashlib.sha256(text.encode()).hexdigest())

    def test_digest_changes_with_mode(self) -> None:
        a = index_from_records([rec("a", mode=0o644)])
        b = index_from_records([rec("a", mode=0o755)])
        self.assertNotEqual(index_digest(a), index_digest(b))

    def test_digest_changes_with_path(self) -> None:
        self.assertNotEqual(
            index_digest(index_from_records([rec("a")])),
            index_digest(index_from_records([rec("b")])),
        )

    def test_digest_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            index_digest([rec("a")])  # type: ignore[arg-type]


class TestDataclassesAreFrozen(unittest.TestCase):
    def test_file_record_is_immutable(self) -> None:
        r = rec("a")
        with self.assertRaises(AttributeError):
            r.size = 1  # type: ignore[misc]

    def test_digest_index_is_immutable(self) -> None:
        idx = DigestIndex((rec("a"),))
        with self.assertRaises(AttributeError):
            idx.entries = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
