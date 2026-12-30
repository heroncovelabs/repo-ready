import hashlib
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d30a_digest_index_040 import (
    DEFAULT_MODE,
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeViolation,
    RenamePair,
    build_index,
    canonical_digest,
    canonical_text,
    diff_indexes,
    find_mode_violations,
    index_directory,
)

H_A = hashlib.sha256(b"a").hexdigest()
H_B = hashlib.sha256(b"b").hexdigest()
H_C = hashlib.sha256(b"c").hexdigest()


def rec(path: str, digest: str = H_A, mode: int = DEFAULT_MODE, size: int = 1) -> FileRecord:
    return FileRecord(path=path, digest=digest, mode=mode, size=size)


class TestFileRecord(unittest.TestCase):
    def test_valid_record_fields(self) -> None:
        r = FileRecord("src/a.py", H_A, 0o755, 3)
        self.assertEqual((r.path, r.digest, r.mode, r.size), ("src/a.py", H_A, 0o755, 3))

    def test_defaults(self) -> None:
        r = FileRecord("a", H_A)
        self.assertEqual((r.mode, r.size), (DEFAULT_MODE, 0))

    def test_frozen(self) -> None:
        r = rec("a")
        with self.assertRaises(FrozenInstanceError):
            r.path = "b"  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path=b"a", digest=H_A)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="", digest=H_A)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="/etc/passwd", digest=H_A)

    def test_dot_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a/../b", digest=H_A)

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="./a", digest=H_A)

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a//b", digest=H_A)

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a/", digest=H_A)

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\\b", digest=H_A)

    def test_control_character_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\nb", digest=H_A)

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a\x00b", digest=H_A)

    def test_digest_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", digest=bytes.fromhex(H_A))  # type: ignore[arg-type]

    def test_digest_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A.upper())

    def test_digest_wrong_length_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A[:-1])

    def test_digest_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest="g" * 64)

    def test_mode_bool_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", digest=H_A, mode=True)  # type: ignore[arg-type]

    def test_mode_float_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", digest=H_A, mode=420.0)  # type: ignore[arg-type]

    def test_mode_huge_int_rejected_cleanly(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A, mode=10**30)

    def test_mode_negative_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A, mode=-1)

    def test_mode_above_max_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A, mode=0o10000)

    def test_mode_boundary_values_accepted(self) -> None:
        self.assertEqual(FileRecord("a", H_A, mode=0).mode, 0)
        self.assertEqual(FileRecord("a", H_A, mode=0o7777).mode, 0o7777)

    def test_size_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", digest=H_A, size=False)  # type: ignore[arg-type]

    def test_size_negative_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A, size=-1)

    def test_size_too_large_rejected_cleanly(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", digest=H_A, size=2**63)

    def test_size_boundary_accepted(self) -> None:
        self.assertEqual(FileRecord("a", H_A, size=2**63 - 1).size, 2**63 - 1)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.paths(), ())
        self.assertIsNone(idx.get("a"))

    def test_records_sorted_by_path(self) -> None:
        idx = DigestIndex((rec("b"), rec("a/z"), rec("a")))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", H_B)))

    def test_records_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([rec("a")])  # type: ignore[arg-type]

    def test_records_must_be_file_records(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((("a", H_A),))  # type: ignore[arg-type]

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


class TestBuildIndex(unittest.TestCase):
    def test_happy_path_digests_and_sizes(self) -> None:
        idx = build_index({"a.txt": b"a", "d/b.txt": b"bb"})
        self.assertEqual(idx.get("a.txt"), FileRecord("a.txt", H_A, DEFAULT_MODE, 1))
        self.assertEqual(idx.get("d/b.txt").size, 2)
        self.assertEqual(idx.get("d/b.txt").digest, hashlib.sha256(b"bb").hexdigest())

    def test_empty_mapping_gives_empty_index(self) -> None:
        self.assertEqual(len(build_index({})), 0)

    def test_empty_content_is_valid(self) -> None:
        idx = build_index({"empty": b""})
        self.assertEqual(idx.get("empty").size, 0)
        self.assertEqual(idx.get("empty").digest, hashlib.sha256(b"").hexdigest())

    def test_bytearray_content_accepted(self) -> None:
        self.assertEqual(build_index({"a": bytearray(b"a")}), build_index({"a": b"a"}))

    def test_modes_applied(self) -> None:
        idx = build_index({"run.sh": b"x", "a": b"y"}, modes={"run.sh": 0o755})
        self.assertEqual(idx.get("run.sh").mode, 0o755)
        self.assertEqual(idx.get("a").mode, DEFAULT_MODE)

    def test_mode_for_unknown_file_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"x"}, modes={"ghost": 0o755})

    def test_invalid_mode_rejected_even_for_ignored_file(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"build/x": b"x"}, modes={"build/x": 0o77777}, ignore=["build"])

    def test_bad_mode_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": b"x"}, modes={"a": "755"})  # type: ignore[dict-item]

    def test_modes_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": b"x"}, modes=[("a", 0o755)])  # type: ignore[arg-type]

    def test_files_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            build_index([("a", b"x")])  # type: ignore[arg-type]

    def test_content_must_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": "text"})  # type: ignore[dict-item]

    def test_content_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": [b"x"]})  # type: ignore[dict-item]

    def test_path_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index({1: b"x"})  # type: ignore[dict-item]

    def test_bad_path_key_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"../x": b"x"})

    def test_ignore_glob_excludes_matching_files(self) -> None:
        idx = build_index({"a.pyc": b"1", "a.py": b"2", "pkg/b.pyc": b"3"}, ignore=["*.pyc"])
        self.assertEqual(idx.paths(), ("a.py",))

    def test_ignore_directory_excludes_subtree(self) -> None:
        idx = build_index({"build/x/y": b"1", "src/z": b"2"}, ignore=["build"])
        self.assertEqual(idx.paths(), ("src/z",))

    def test_ignore_path_glob_with_slash(self) -> None:
        idx = build_index({"docs/a.md": b"1", "src/docs/b.md": b"2"}, ignore=["docs/*"])
        self.assertEqual(idx.paths(), ("src/docs/b.md",))

    def test_ignore_pattern_without_match_keeps_everything(self) -> None:
        self.assertEqual(len(build_index({"a": b"1"}, ignore=["nomatch"])), 1)

    def test_ignore_none_is_default(self) -> None:
        self.assertEqual(build_index({"a": b"1"}, ignore=None), build_index({"a": b"1"}))

    def test_ignore_empty_iterable_is_valid(self) -> None:
        self.assertEqual(len(build_index({"a": b"1"}, ignore=[])), 1)

    def test_ignore_as_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": b"1"}, ignore="*.pyc")

    def test_ignore_non_str_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": b"1"}, ignore=[1])

    def test_ignore_empty_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"1"}, ignore=[""])

    def test_ignore_control_char_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b"1"}, ignore=["a\n"])

    def test_malformed_ignore_rejected_even_if_nothing_matches(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({}, ignore=[""])

    def test_determinism_independent_of_insertion_order(self) -> None:
        one = build_index({"b": b"1", "a": b"2", "c/d": b"3"})
        two = build_index({"c/d": b"3", "a": b"2", "b": b"1"})
        self.assertEqual(canonical_text(one), canonical_text(two))


class TestCanonical(unittest.TestCase):
    def test_empty_index_text_and_digest(self) -> None:
        self.assertEqual(canonical_text(DigestIndex()), "")
        self.assertEqual(canonical_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_line_format(self) -> None:
        idx = DigestIndex((FileRecord("x/y", H_A, 0o755, 12),))
        self.assertEqual(canonical_text(idx), f"{H_A}  0755  12  x/y\n")

    def test_zero_mode_padded(self) -> None:
        idx = DigestIndex((FileRecord("x", H_A, 0, 0),))
        self.assertEqual(canonical_text(idx), f"{H_A}  0000  0  x\n")

    def test_digest_of_text(self) -> None:
        idx = build_index({"a": b"a"})
        expected = hashlib.sha256(canonical_text(idx).encode()).hexdigest()
        self.assertEqual(canonical_digest(idx), expected)

    def test_digest_changes_with_content(self) -> None:
        self.assertNotEqual(canonical_digest(build_index({"a": b"1"})), canonical_digest(build_index({"a": b"2"})))

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            canonical_digest(build_index({"a": b"1"})),
            canonical_digest(build_index({"a": b"1"}, modes={"a": 0o755})),
        )

    def test_canonical_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text([rec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            canonical_digest(None)  # type: ignore[arg-type]


class TestModeViolations(unittest.TestCase):
    def test_no_violations_when_all_allowed(self) -> None:
        idx = build_index({"a": b"1"}, modes={"a": 0o644})
        self.assertEqual(find_mode_violations(idx, [0o644]), ())

    def test_reports_disallowed_modes_sorted(self) -> None:
        idx = build_index({"b": b"1", "a": b"2", "c": b"3"}, modes={"b": 0o777, "a": 0o755})
        self.assertEqual(
            find_mode_violations(idx, [0o644]),
            (ModeViolation("a", 0o755), ModeViolation("b", 0o777)),
        )

    def test_empty_allowed_flags_everything(self) -> None:
        idx = build_index({"a": b"1"})
        self.assertEqual(find_mode_violations(idx, []), (ModeViolation("a", DEFAULT_MODE),))

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(find_mode_violations(DigestIndex(), [0o644]), ())

    def test_allowed_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            find_mode_violations(DigestIndex(), "644")  # type: ignore[arg-type]

    def test_allowed_entry_validated(self) -> None:
        with self.assertRaises(TypeError):
            find_mode_violations(DigestIndex(), [True])  # type: ignore[list-item]
        with self.assertRaises(DigestIndexError):
            find_mode_violations(DigestIndex(), [-5])

    def test_index_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            find_mode_violations({}, [0o644])  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_have_empty_diff(self) -> None:
        idx = build_index({"a": b"1", "b": b"2"})
        d = diff_indexes(idx, idx)
        self.assertTrue(d.is_empty)
        self.assertEqual(d, IndexDiff())

    def test_two_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added(self) -> None:
        d = diff_indexes(DigestIndex(), build_index({"n": b"1"}))
        self.assertEqual(d.added, ("n",))
        self.assertEqual((d.removed, d.modified, d.mode_changed, d.renamed), ((), (), (), ()))
        self.assertFalse(d.is_empty)

    def test_removed(self) -> None:
        d = diff_indexes(build_index({"o": b"1"}), DigestIndex())
        self.assertEqual(d.removed, ("o",))
        self.assertEqual(d.added, ())

    def test_modified_content(self) -> None:
        d = diff_indexes(build_index({"a": b"1"}), build_index({"a": b"2"}))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.added + d.removed + d.mode_changed, ())

    def test_mode_changed_only(self) -> None:
        d = diff_indexes(build_index({"a": b"1"}), build_index({"a": b"1"}, modes={"a": 0o755}))
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())

    def test_rename_pairs_same_digest(self) -> None:
        d = diff_indexes(build_index({"old.txt": b"same"}), build_index({"new.txt": b"same"}))
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", hashlib.sha256(b"same").hexdigest()),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_not_paired_when_content_differs(self) -> None:
        d = diff_indexes(build_index({"old": b"1"}), build_index({"new": b"2"}))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("new",))
        self.assertEqual(d.removed, ("old",))

    def test_duplicate_digests_pair_one_to_one_in_sorted_order(self) -> None:
        old = build_index({"x1": b"s", "x2": b"s"})
        new = build_index({"y2": b"s", "y1": b"s", "y3": b"s"})
        d = diff_indexes(old, new)
        self.assertEqual(
            [(p.old_path, p.new_path) for p in d.renamed],
            [("x1", "y1"), ("x2", "y2")],
        )
        self.assertEqual(d.added, ("y3",))
        self.assertEqual(d.removed, ())

    def test_rename_and_modification_together(self) -> None:
        old = build_index({"a": b"1", "gone": b"keep"})
        new = build_index({"a": b"2", "moved": b"keep"})
        d = diff_indexes(old, new)
        self.assertEqual(d.modified, ("a",))
        self.assertEqual([(p.old_path, p.new_path) for p in d.renamed], [("gone", "moved")])

    def test_output_sorted(self) -> None:
        d = diff_indexes(DigestIndex(), build_index({"z": b"1", "m": b"2", "a": b"3"}))
        self.assertEqual(d.added, ("a", "m", "z"))

    def test_diff_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(None, DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), {})  # type: ignore[arg-type]


class TestIndexDirectory(unittest.TestCase):
    def test_indexes_files_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "a.txt").write_bytes(b"a")
            (root / "sub" / "b.txt").write_bytes(b"bb")
            idx = index_directory(root)
            self.assertEqual(idx.paths(), ("a.txt", "sub/b.txt"))
            self.assertEqual(idx.get("sub/b.txt").size, 2)
            self.assertEqual(idx.get("a.txt").digest, H_A)

    def test_ignore_applies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "x.pyc").write_bytes(b"1")
            (root / "m.py").write_bytes(b"2")
            self.assertEqual(index_directory(root, ignore=["__pycache__"]).paths(), ("m.py",))

    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(len(index_directory(tmp)), 0)

    @unittest.skipUnless(hasattr(os, "chmod") and os.name == "posix", "POSIX modes only")
    def test_mode_read_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run.sh"
            p.write_bytes(b"x")
            os.chmod(p, 0o755)
            self.assertEqual(index_directory(tmp).get("run.sh").mode, 0o755)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "t"
            target.write_bytes(b"x")
            try:
                os.symlink(target, Path(tmp) / "link")
            except OSError:
                self.skipTest("cannot create symlink")
            with self.assertRaises(DigestIndexError):
                index_directory(tmp)

    def test_missing_root_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DigestIndexError):
                index_directory(os.path.join(tmp, "missing"))

    def test_file_root_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "f"
            f.write_bytes(b"x")
            with self.assertRaises(DigestIndexError):
                index_directory(f)

    def test_root_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            index_directory(42)  # type: ignore[arg-type]

    def test_ignore_type_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TypeError):
                index_directory(tmp, ignore="*.py")


if __name__ == "__main__":
    unittest.main()
