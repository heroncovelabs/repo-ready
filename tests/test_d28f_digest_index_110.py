import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_110 import (
    DigestIndexError,
    FileEntry,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    diff_indexes,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_EMPTY = hashlib.sha256(b"").hexdigest()
H_X = "a" * 64


def entry(path: str = "a.txt", sha: str = H_A, size: int = 6, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, sha, size, mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"alpha\n", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_is_frozen_dataclass(self) -> None:
        e = entry()
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a.txt", H_A, 6, 0o644))
        with self.assertRaises(Exception):
            e.size = 1  # type: ignore[misc]

    def test_nested_path_accepted(self) -> None:
        self.assertEqual(entry("pkg/sub/x.py").path, "pkg/sub/x.py")

    def test_boundary_size_zero_and_max(self) -> None:
        self.assertEqual(entry(size=0).size, 0)
        self.assertEqual(entry(size=(1 << 63) - 1).size, (1 << 63) - 1)

    def test_boundary_mode_range(self) -> None:
        self.assertEqual(entry(mode=0).mode, 0)
        self.assertEqual(entry(mode=0o7777).mode, 0o7777)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(b"a.txt", H_A, 6, 0o644)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry(["a.txt"], H_A, 6, 0o644)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("/etc/passwd")

    def test_dot_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a/../b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("./a")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a//b")
        with self.assertRaises(DigestIndexError):
            entry("a/")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\\b")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\x00b")

    def test_non_utf8_surrogate_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry("a\udcff")

    def test_sha256_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a.txt", bytes.fromhex(H_A), 6, 0o644)  # type: ignore[arg-type]

    def test_sha256_wrong_length_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a.txt", H_A[:-1], 6, 0o644)

    def test_sha256_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a.txt", H_A.upper(), 6, 0o644)

    def test_sha256_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a.txt", "g" * 64, 6, 0o644)

    def test_sha256_trailing_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a.txt", H_A + "\n", 6, 0o644)

    def test_size_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            entry(size=True)  # type: ignore[arg-type]

    def test_size_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            entry(size=6.0)  # type: ignore[arg-type]

    def test_size_negative_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(size=-1)

    def test_size_too_large_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(size=1 << 64)

    def test_size_huge_int_rejected_as_digest_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(size=10 ** 100)

    def test_mode_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            entry(mode=False)  # type: ignore[arg-type]

    def test_mode_out_of_range_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=-1)
        with self.assertRaises(DigestIndexError):
            entry(mode=0o10000)

    def test_mode_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            entry(mode="644")  # type: ignore[arg-type]

    def test_entries_hashable_in_sets(self) -> None:
        self.assertEqual(len({entry(), entry()}), 1)


class TestBuildIndex(TempTreeCase):
    def test_empty_directory_gives_empty_tuple(self) -> None:
        self.assertEqual(build_index(self.root), ())

    def test_single_file(self) -> None:
        self.put("a.txt")
        (only,) = build_index(self.root)
        self.assertEqual((only.path, only.sha256, only.size), ("a.txt", H_A, 6))

    def test_sorted_by_posix_path_regardless_of_creation_order(self) -> None:
        self.put("z.txt")
        self.put("sub/m.txt")
        self.put("a.txt")
        paths = [e.path for e in build_index(self.root)]
        self.assertEqual(paths, ["a.txt", "sub/m.txt", "z.txt"])

    def test_empty_file_digest_and_zero_size(self) -> None:
        self.put("empty", b"")
        (e,) = build_index(self.root)
        self.assertEqual((e.sha256, e.size), (H_EMPTY, 0))

    def test_large_file_is_hashed_in_chunks_correctly(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.put("big.bin", data)
        (e,) = build_index(self.root)
        self.assertEqual(e.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(e.size, len(data))

    def test_mode_bits_recorded(self) -> None:
        self.put("run.sh", mode=0o755)
        (e,) = build_index(self.root)
        self.assertEqual(e.mode, 0o755)

    def test_symlink_is_skipped(self) -> None:
        self.put("real.txt")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        self.assertEqual([e.path for e in build_index(self.root)], ["real.txt"])

    def test_symlinked_directory_not_followed(self) -> None:
        other_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(other_tmp.cleanup)
        other = Path(other_tmp.name)
        (other / "hidden.txt").write_bytes(b"x")
        os.symlink(other, self.root / "linkdir")
        self.assertEqual(build_index(self.root), ())

    def test_fifo_is_skipped(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("no mkfifo")
        os.mkfifo(self.root / "pipe")
        self.put("a.txt")
        self.assertEqual([e.path for e in build_index(self.root)], ["a.txt"])

    def test_accepts_pathlike_and_str(self) -> None:
        self.put("a.txt")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_root_must_be_str_or_pathlike(self) -> None:
        with self.assertRaises(TypeError):
            build_index(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_root_missing_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_root_is_file_rejected(self) -> None:
        f = self.put("a.txt")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    def test_ignore_none_means_no_ignores(self) -> None:
        self.put("a.pyc")
        self.assertEqual(len(build_index(self.root, None)), 1)

    def test_ignore_empty_list_ignores_nothing(self) -> None:
        self.put("a.pyc")
        self.assertEqual(len(build_index(self.root, [])), 1)

    def test_ignore_component_pattern_matches_at_any_depth(self) -> None:
        self.put("a.pyc")
        self.put("pkg/b.pyc")
        self.put("pkg/keep.py")
        paths = [e.path for e in build_index(self.root, ["*.pyc"])]
        self.assertEqual(paths, ["pkg/keep.py"])

    def test_ignore_directory_name_excludes_contents(self) -> None:
        self.put("__pycache__/x.txt")
        self.put("src/__pycache__/y.txt")
        self.put("src/z.txt")
        paths = [e.path for e in build_index(self.root, ["__pycache__"])]
        self.assertEqual(paths, ["src/z.txt"])

    def test_ignore_full_path_pattern(self) -> None:
        self.put("build/out.o")
        self.put("src/build/keep.o")
        paths = [e.path for e in build_index(self.root, ["build/*"])]
        self.assertIn("src/build/keep.o", paths)
        self.assertNotIn("build/out.o", paths)

    def test_ignore_pattern_is_case_sensitive(self) -> None:
        self.put("A.PYC")
        self.assertEqual(len(build_index(self.root, ["*.pyc"])), 1)

    def test_ignore_must_be_iterable_of_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, "*.pyc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, [b"*.pyc"])  # type: ignore[list-item]

    def test_ignore_empty_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, [""])

    def test_ignore_leading_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["/abs/*"])

    def test_ignore_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["build/"])

    def test_ignore_backslash_and_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["a\\b"])
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["a\x00"])

    def test_ignore_invalid_item_rejected_even_when_tree_empty(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, [1])  # type: ignore[list-item]

    def test_deterministic_across_calls(self) -> None:
        for i in range(5):
            self.put(f"d{i % 2}/f{i}.txt", bytes([i]))
        self.assertEqual(build_index(self.root), build_index(self.root))


class TestDiffIndexes(unittest.TestCase):
    def test_both_empty_is_identical(self) -> None:
        d = diff_indexes((), ())
        self.assertEqual(d, IndexDiff())
        self.assertTrue(d.identical)

    def test_identical_nonempty(self) -> None:
        idx = (entry("a.txt"), entry("b.txt", H_B))
        self.assertTrue(diff_indexes(idx, idx).identical)

    def test_added(self) -> None:
        d = diff_indexes((), (entry("a.txt"),))
        self.assertEqual(d.added, ("a.txt",))
        self.assertFalse(d.identical)

    def test_removed(self) -> None:
        d = diff_indexes((entry("a.txt"),), ())
        self.assertEqual(d.removed, ("a.txt",))
        self.assertFalse(d.identical)

    def test_modified_content(self) -> None:
        d = diff_indexes((entry("a.txt", H_A),), (entry("a.txt", H_X),))
        self.assertEqual(d.modified, ("a.txt",))
        self.assertEqual(d.added + d.removed + d.renamed, ())

    def test_mode_changed_only(self) -> None:
        d = diff_indexes((entry("a.txt", mode=0o644),), (entry("a.txt", mode=0o755),))
        self.assertEqual(d.mode_changed, (ModeChange("a.txt", 0o644, 0o755),))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.identical)

    def test_modified_and_mode_changed_together(self) -> None:
        d = diff_indexes((entry("a.txt", H_A, mode=0o644),), (entry("a.txt", H_X, mode=0o600),))
        self.assertEqual(d.modified, ("a.txt",))
        self.assertEqual(d.mode_changed, (ModeChange("a.txt", 0o644, 0o600),))

    def test_rename_detected_by_digest(self) -> None:
        d = diff_indexes((entry("old.txt", H_A),), (entry("new.txt", H_A),))
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", H_A, 0o644, 0o644),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_records_mode_of_both_sides(self) -> None:
        d = diff_indexes((entry("old.sh", H_A, mode=0o644),), (entry("new.sh", H_A, mode=0o755),))
        self.assertEqual(d.renamed[0].old_mode, 0o644)
        self.assertEqual(d.renamed[0].new_mode, 0o755)

    def test_rename_requires_same_size(self) -> None:
        d = diff_indexes((entry("old.txt", H_A, size=6),), (entry("new.txt", H_A, size=7),))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("new.txt",))
        self.assertEqual(d.removed, ("old.txt",))

    def test_rename_requires_same_digest(self) -> None:
        d = diff_indexes((entry("old.txt", H_A),), (entry("new.txt", H_B, size=6),))
        self.assertEqual(d.renamed, ())

    def test_rename_pairing_is_greedy_in_sorted_order(self) -> None:
        old = (entry("z.txt", H_EMPTY, size=0), entry("y.txt", H_EMPTY, size=0))
        new = (entry("b.txt", H_EMPTY, size=0), entry("a.txt", H_EMPTY, size=0))
        d = diff_indexes(old, new)
        self.assertEqual(
            [(r.old_path, r.new_path) for r in d.renamed],
            [("y.txt", "a.txt"), ("z.txt", "b.txt")],
        )
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_leftover_stays_added_or_removed(self) -> None:
        old = (entry("a.txt", H_A), entry("b.txt", H_A))
        new = (entry("c.txt", H_A),)
        d = diff_indexes(old, new)
        self.assertEqual(len(d.renamed), 1)
        self.assertEqual(d.renamed[0].old_path, "a.txt")
        self.assertEqual(d.removed, ("b.txt",))
        self.assertEqual(d.added, ())

    def test_common_path_is_never_a_rename_target(self) -> None:
        d = diff_indexes((entry("a.txt", H_A), entry("b.txt", H_B)), (entry("a.txt", H_A), entry("c.txt", H_B)))
        self.assertEqual(d.renamed[0].old_path, "b.txt")
        self.assertEqual(d.renamed[0].new_path, "c.txt")
        self.assertEqual(d.modified, ())

    def test_outputs_sorted_by_path(self) -> None:
        d = diff_indexes((), (entry("z.txt", H_X), entry("m.txt", H_B), entry("a.txt", H_A)))
        self.assertEqual(d.added, ("a.txt", "m.txt", "z.txt"))

    def test_input_order_does_not_matter(self) -> None:
        a = (entry("a.txt", H_A), entry("b.txt", H_B))
        b = (entry("b.txt", H_X), entry("c.txt", H_A))
        self.assertEqual(diff_indexes(a, b), diff_indexes(tuple(reversed(a)), tuple(reversed(b))))

    def test_accepts_generators_and_lists(self) -> None:
        d = diff_indexes((e for e in [entry("a.txt")]), [entry("a.txt")])
        self.assertTrue(d.identical)

    def test_end_to_end_with_build_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"alpha\n")
            (root / "b.txt").write_bytes(b"beta\n")
            for name in ("a.txt", "b.txt"):
                os.chmod(root / name, 0o644)
            before = build_index(root)
            os.rename(root / "a.txt", root / "moved.txt")
            after = build_index(root)
            d = diff_indexes(before, after)
            self.assertEqual(d.renamed, (RenamePair("a.txt", "moved.txt", H_A, 0o644, 0o644),))
            self.assertEqual(d.modified, ())

    def test_old_must_be_iterable_of_entries(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(None, ())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(5, ())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes("abc", ())  # type: ignore[arg-type]

    def test_new_must_be_iterable_of_entries(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes((), None)  # type: ignore[arg-type]

    def test_mapping_rejected_as_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes({"a.txt": entry()}, ())  # type: ignore[arg-type]

    def test_non_entry_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes((("a.txt", H_A, 6, 0o644),), ())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes((), [None])  # type: ignore[list-item]

    def test_list_record_is_not_hashed_and_rejected_cleanly(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([[1, 2]], ())  # type: ignore[list-item]

    def test_duplicate_path_in_old_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes((entry("a.txt"), entry("a.txt", H_B)), ())

    def test_duplicate_path_in_new_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes((), (entry("a.txt"), entry("a.txt")))

    def test_duplicate_path_rejected_even_when_identical(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes((entry("a.txt"), entry("a.txt")), (entry("a.txt"),))


class TestDataclasses(unittest.TestCase):
    def test_index_diff_defaults_identical(self) -> None:
        self.assertTrue(IndexDiff().identical)

    def test_index_diff_not_identical_when_any_field_set(self) -> None:
        self.assertFalse(IndexDiff(modified=("a",)).identical)
        self.assertFalse(IndexDiff(renamed=(RenamePair("a", "b", H_A, 0, 0),)).identical)
        self.assertFalse(IndexDiff(mode_changed=(ModeChange("a", 0, 1),)).identical)


if __name__ == "__main__":
    unittest.main()
