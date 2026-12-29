import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_190 import (
    ContentChange,
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_digest_index,
    diff_digest_indexes,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, sha: str = H_A, mode: int = 0o644) -> FileRecord:
    return FileRecord(path, sha, mode)


class TempTreeCase(unittest.TestCase):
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
    def test_valid_record(self) -> None:
        r = FileRecord("pkg/a.txt", H_A, 0o644)
        self.assertEqual((r.path, r.sha256, r.mode), ("pkg/a.txt", H_A, 0o644))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec("a").path = "b"  # type: ignore[misc]

    def test_mode_boundaries_accepted(self) -> None:
        self.assertEqual(rec("a", mode=0).mode, 0)
        self.assertEqual(rec("a", mode=0o7777).mode, 0o7777)

    def test_rejects_mode_above_range(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=0o10000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=-1)

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=True)

    def test_rejects_float_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=420.0)  # type: ignore[arg-type]

    def test_rejects_huge_int_mode_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=10**400)

    def test_rejects_list_mode_without_type_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=[0o644])  # type: ignore[arg-type]

    def test_rejects_non_string_path(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    FileRecord(bad, H_A, 0o644)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_rejects_parent_and_dot_components(self) -> None:
        for bad in ("../a", "a/../b", "./a", "a/./b", "a//b", "a/"):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    rec(bad)

    def test_rejects_backslash_and_nul(self) -> None:
        for bad in ("a\\b", "a\x00b"):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    rec(bad)

    def test_rejects_str_subclass_path(self) -> None:
        class Sub(str):
            pass

        with self.assertRaises(DigestIndexError):
            rec(Sub("a"))

    def test_rejects_uppercase_or_short_digest(self) -> None:
        for bad in (H_A.upper(), H_A[:-1], H_A + "0", "g" * 64, None, 0):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    FileRecord("a", bad, 0o644)  # type: ignore[arg-type]


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.paths, ())
        self.assertEqual(idx.by_path(), {})

    def test_sorts_records_by_path(self) -> None:
        idx = DigestIndex([rec("b"), rec("a/z"), rec("a")])
        self.assertEqual(idx.paths, ("a", "a/z", "b"))
        self.assertIsInstance(idx.records, tuple)

    def test_equal_inputs_in_different_order_compare_equal(self) -> None:
        self.assertEqual(
            DigestIndex((rec("a"), rec("b"))), DigestIndex((rec("b"), rec("a")))
        )

    def test_by_path_maps_records(self) -> None:
        idx = DigestIndex((rec("a"), rec("b", H_B)))
        self.assertEqual(idx.by_path()["b"].sha256, H_B)

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "duplicate"):
            DigestIndex((rec("a"), rec("a", H_B)))

    def test_rejects_non_record_entries(self) -> None:
        for bad in (("a", H_A, 0o644), {"path": "a"}, None):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    DigestIndex((bad,))  # type: ignore[arg-type]

    def test_rejects_record_subclass(self) -> None:
        class Sub(FileRecord):
            pass

        with self.assertRaises(DigestIndexError):
            DigestIndex((Sub("a", H_A, 0o644),))

    def test_rejects_non_sequence_records(self) -> None:
        for bad in ("abc", None, 5, {rec("a")}, rec("a")):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    DigestIndex(bad)  # type: ignore[arg-type]

    def test_unhashable_record_in_list_raises_domain_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([["a", H_A, 0o644]])  # type: ignore[list-item]


class TestBuildDigestIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_digest_index(self.root), DigestIndex())

    def test_indexes_nested_files_with_posix_paths(self) -> None:
        self.write("a.txt", b"alpha\n", 0o600)
        self.write("pkg/sub/b.txt", b"beta\n")
        idx = build_digest_index(self.root)
        self.assertEqual(idx.paths, ("a.txt", "pkg/sub/b.txt"))
        by = idx.by_path()
        self.assertEqual(by["a.txt"].sha256, H_A)
        self.assertEqual(by["a.txt"].mode, 0o600)
        self.assertEqual(by["pkg/sub/b.txt"].sha256, H_B)

    def test_accepts_str_root(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_digest_index(str(self.root)).paths, ("a.txt",))

    def test_same_tree_gives_equal_index(self) -> None:
        self.write("x/1", b"alpha\n")
        self.write("y/2", b"beta\n")
        self.assertEqual(build_digest_index(self.root), build_digest_index(self.root))

    def test_empty_file_digest(self) -> None:
        self.write("empty", b"")
        self.assertEqual(
            build_digest_index(self.root).by_path()["empty"].sha256,
            hashlib.sha256(b"").hexdigest(),
        )

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.write("big", data)
        self.assertEqual(
            build_digest_index(self.root).by_path()["big"].sha256,
            hashlib.sha256(data).hexdigest(),
        )

    def test_ignore_by_basename(self) -> None:
        self.write("keep.txt")
        self.write("debug.log")
        self.write("pkg/inner.log")
        idx = build_digest_index(self.root, ignore=["*.log"])
        self.assertEqual(idx.paths, ("keep.txt",))

    def test_ignore_full_relative_path(self) -> None:
        self.write("a/gen.py")
        self.write("b/gen.py")
        idx = build_digest_index(self.root, ignore=["a/*.py"])
        self.assertEqual(idx.paths, ("b/gen.py",))

    def test_ignore_directory_prunes_subtree(self) -> None:
        self.write("build/out/x.bin")
        self.write("build/y.bin")
        self.write("src/main.py")
        idx = build_digest_index(self.root, ignore=["build"])
        self.assertEqual(idx.paths, ("src/main.py",))

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md")
        self.assertEqual(
            build_digest_index(self.root, ignore=["readme.md"]).paths, ("README.md",)
        )

    def test_ignore_none_and_empty_iterable_ignore_nothing(self) -> None:
        self.write("a")
        self.assertEqual(build_digest_index(self.root, ignore=None).paths, ("a",))
        self.assertEqual(build_digest_index(self.root, ignore=()).paths, ("a",))

    def test_ignore_accepts_generator(self) -> None:
        self.write("a.log")
        self.write("b")
        idx = build_digest_index(self.root, ignore=(p for p in ["*.log"]))
        self.assertEqual(idx.paths, ("b",))

    def test_rejects_missing_root(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "root"):
            build_digest_index(self.root / "missing")

    def test_rejects_file_as_root(self) -> None:
        path = self.write("f")
        with self.assertRaises(DigestIndexError):
            build_digest_index(path)

    def test_rejects_invalid_root_types(self) -> None:
        for bad in (None, 1, b"/tmp", ["/tmp"], ""):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_digest_index(bad)  # type: ignore[arg-type]

    def test_rejects_nul_in_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index("a\x00b")

    def test_rejects_str_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root, ignore="*.log")  # type: ignore[arg-type]

    def test_rejects_non_iterable_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root, ignore=5)  # type: ignore[arg-type]

    def test_rejects_bad_ignore_entries(self) -> None:
        for bad in ([""], [None], [b"*.log"], [["*.log"]], ["a\x00"]):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_digest_index(self.root, ignore=bad)  # type: ignore[arg-type]

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_indexed_or_followed(self) -> None:
        target = self.write("real/data.txt")
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_bytes(b"s")
        root = self.root / "tree"
        root.mkdir()
        (root / "file.txt").write_bytes(b"alpha\n")
        try:
            os.symlink(target, root / "link.txt")
            os.symlink(outside, root / "linkdir")
        except OSError:
            self.skipTest("cannot create symlinks")
        idx = build_digest_index(root)
        self.assertEqual(idx.paths, ("file.txt",))


class TestDiffIdentical(unittest.TestCase):
    def test_empty_indexes_are_identical(self) -> None:
        diff = diff_digest_indexes(DigestIndex(), DigestIndex())
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.identical)

    def test_same_index_is_identical(self) -> None:
        idx = DigestIndex((rec("a"), rec("b", H_B)))
        self.assertTrue(diff_digest_indexes(idx, idx).identical)

    def test_result_is_frozen(self) -> None:
        diff = diff_digest_indexes(DigestIndex(), DigestIndex())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]


class TestDiffChanges(unittest.TestCase):
    def test_added_and_removed_sorted(self) -> None:
        old = DigestIndex((rec("z", H_A), rec("m", H_B)))
        new = DigestIndex((rec("c", H_C), rec("a", H_C)))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.added, ("a", "c"))
        self.assertEqual(diff.removed, ("m", "z"))
        self.assertFalse(diff.identical)

    def test_content_modified(self) -> None:
        old = DigestIndex((rec("a", H_A),))
        new = DigestIndex((rec("a", H_B),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.modified, (ContentChange("a", H_A, H_B),))
        self.assertEqual(diff.added + diff.removed, ())

    def test_mode_changed(self) -> None:
        old = DigestIndex((rec("a", mode=0o644),))
        new = DigestIndex((rec("a", mode=0o755),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())

    def test_check_mode_false_ignores_mode(self) -> None:
        old = DigestIndex((rec("a", mode=0o644),))
        new = DigestIndex((rec("a", mode=0o755),))
        self.assertTrue(diff_digest_indexes(old, new, check_mode=False).identical)

    def test_content_and_mode_both_reported(self) -> None:
        old = DigestIndex((rec("a", H_A, 0o644),))
        new = DigestIndex((rec("a", H_B, 0o600),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(len(diff.mode_changed), 1)

    def test_mode_change_on_renamed_file_is_recorded(self) -> None:
        old = DigestIndex((rec("old", H_A, 0o644),))
        new = DigestIndex((rec("new", H_A, 0o755),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(
            diff.renamed, (RenamePair("old", "new", H_A, 0o644, 0o755),)
        )
        self.assertEqual(diff.mode_changed, ())

    def test_identical_flag_false_for_each_kind(self) -> None:
        base = DigestIndex((rec("a"),))
        others = [
            DigestIndex(),
            DigestIndex((rec("a"), rec("b", H_B))),
            DigestIndex((rec("a", H_B),)),
            DigestIndex((rec("a", mode=0o600),)),
        ]
        for other in others:
            with self.subTest(other=other):
                self.assertFalse(diff_digest_indexes(base, other).identical)


class TestRenamePairing(unittest.TestCase):
    def test_simple_rename(self) -> None:
        old = DigestIndex((rec("a.txt", H_A),))
        new = DigestIndex((rec("b.txt", H_A),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a.txt", "b.txt", H_A, 0o644, 0o644),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled(self) -> None:
        old = DigestIndex((rec("a.txt", H_A),))
        new = DigestIndex((rec("b.txt", H_A),))
        diff = diff_digest_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.removed, ("a.txt",))
        self.assertEqual(diff.added, ("b.txt",))

    def test_rename_requires_same_digest(self) -> None:
        old = DigestIndex((rec("a", H_A),))
        new = DigestIndex((rec("b", H_B),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.added, ("b",))

    def test_pairing_is_one_to_one_in_sorted_order(self) -> None:
        old = DigestIndex((rec("x", H_A), rec("y", H_A)))
        new = DigestIndex((rec("p", H_A), rec("q", H_A), rec("r", H_A)))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                RenamePair("x", "p", H_A, 0o644, 0o644),
                RenamePair("y", "q", H_A, 0o644, 0o644),
            ),
        )
        self.assertEqual(diff.added, ("r",))
        self.assertEqual(diff.removed, ())

    def test_surplus_removed_stays_removed(self) -> None:
        old = DigestIndex((rec("x", H_A), rec("y", H_A)))
        new = DigestIndex((rec("p", H_A),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("x", "p", H_A, 0o644, 0o644),))
        self.assertEqual(diff.removed, ("y",))

    def test_rename_does_not_pair_with_modified_path(self) -> None:
        old = DigestIndex((rec("a", H_A), rec("b", H_B)))
        new = DigestIndex((rec("b", H_A),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.modified, (ContentChange("b", H_B, H_A),))

    def test_multiple_renames_sorted_by_old_path(self) -> None:
        old = DigestIndex((rec("z", H_B), rec("a", H_A)))
        new = DigestIndex((rec("y", H_B), rec("b", H_A)))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(
            [(p.old_path, p.new_path) for p in diff.renamed],
            [("a", "b"), ("z", "y")],
        )


class TestDiffInputValidation(unittest.TestCase):
    def test_rejects_non_index_arguments(self) -> None:
        for bad in (None, [], (), {}, "x", 0):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    diff_digest_indexes(bad, DigestIndex())  # type: ignore[arg-type]
                with self.assertRaises(DigestIndexError):
                    diff_digest_indexes(DigestIndex(), bad)  # type: ignore[arg-type]

    def test_rejects_non_bool_flags(self) -> None:
        for bad in (0, 1, None, "yes", []):
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    diff_digest_indexes(DigestIndex(), DigestIndex(), check_mode=bad)  # type: ignore[arg-type]
                with self.assertRaises(DigestIndexError):
                    diff_digest_indexes(
                        DigestIndex(), DigestIndex(), detect_renames=bad  # type: ignore[arg-type]
                    )


class TestDeterminism(TempTreeCase):
    def test_build_then_diff_round_trip(self) -> None:
        self.write("a.txt", b"alpha\n", 0o644)
        self.write("dir/b.txt", b"beta\n", 0o644)
        before = build_digest_index(self.root)
        os.rename(self.root / "a.txt", self.root / "renamed.txt")
        os.chmod(self.root / "dir/b.txt", 0o600)
        after = build_digest_index(self.root)
        diff = diff_digest_indexes(before, after)
        self.assertEqual(
            diff.renamed, (RenamePair("a.txt", "renamed.txt", H_A, 0o644, 0o644),)
        )
        self.assertEqual(diff.mode_changed, (ModeChange("dir/b.txt", 0o644, 0o600),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_ignored_change_does_not_affect_diff(self) -> None:
        self.write("a.txt")
        before = build_digest_index(self.root, ignore=["*.log"])
        self.write("noise.log", b"changed")
        after = build_digest_index(self.root, ignore=["*.log"])
        self.assertTrue(diff_digest_indexes(before, after).identical)


if __name__ == "__main__":
    unittest.main()
