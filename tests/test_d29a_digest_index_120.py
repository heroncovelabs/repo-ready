import hashlib
import os
import pathlib
import tempfile
import unittest

from repo_ready.d29a_digest_index_120 import (
    CHUNK_SIZE,
    DigestDiff,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    RenamePair,
    build_index,
    diff_indexes,
    hash_file,
    parse_index_text,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()
H_EMPTY = hashlib.sha256(b"").hexdigest()


def entry(path: str, sha: str = H_A, size: int = 5, mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha, size=size, mode=mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes = b"alpha", mode: int | None = None) -> pathlib.Path:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if mode is not None:
            os.chmod(target, mode)
        return target


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = FileEntry("a/b.txt", H_A, 0, 0o600)
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a/b.txt", H_A, 0, 0o600))

    def test_default_mode_is_644(self) -> None:
        self.assertEqual(FileEntry("x", H_A, 1).mode, 0o644)

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(b"x", H_A, 1)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("", H_A, 1)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("/etc/passwd", H_A, 1)

    def test_rejects_parent_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a/../b", H_A, 1)

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("./a", H_A, 1)

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a//b", H_A, 1)

    def test_rejects_newline_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\nb", H_A, 1)

    def test_rejects_backslash_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\\b", H_A, 1)

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\x00b", H_A, 1)

    def test_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A.upper(), 1)

    def test_rejects_short_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A[:-1], 1)

    def test_rejects_non_string_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", ["a" * 64], 1)  # type: ignore[arg-type]

    def test_rejects_bool_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, True)  # type: ignore[arg-type]

    def test_rejects_float_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1.0)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, -1)

    def test_accepts_huge_size_without_overflow(self) -> None:
        # Huge ints are valid sizes; they must not be converted to float.
        e = FileEntry("x", H_A, 10**400)
        self.assertEqual(e.size, 10**400)

    def test_rejects_mode_above_limit(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1, 0o10000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1, -1)

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1, True)  # type: ignore[arg-type]

    def test_rejects_string_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1, "644")  # type: ignore[arg-type]


class TestDigestIndexConstruction(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.to_text(), "")
        self.assertEqual(idx.paths(), ())

    def test_empty_index_digest_is_sha_of_empty_text(self) -> None:
        self.assertEqual(DigestIndex().digest(), hashlib.sha256(b"").hexdigest())

    def test_entries_are_sorted_by_path(self) -> None:
        idx = DigestIndex((entry("b"), entry("a"), entry("a/z")))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))

    def test_order_of_input_does_not_change_digest(self) -> None:
        one = DigestIndex((entry("a"), entry("b", H_B)))
        two = DigestIndex((entry("b", H_B), entry("a")))
        self.assertEqual(one, two)
        self.assertEqual(one.digest(), two.digest())

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", H_B)))

    def test_non_entry_item_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]

    def test_list_of_list_item_rejected_with_index_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([["a", H_A, 1]])  # type: ignore[list-item]

    def test_entries_must_be_iterable(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(42)  # type: ignore[arg-type]

    def test_entries_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex("abc")  # type: ignore[arg-type]

    def test_get_returns_entry_or_none(self) -> None:
        idx = DigestIndex((entry("a"),))
        self.assertEqual(idx.get("a"), entry("a"))
        self.assertIsNone(idx.get("missing"))

    def test_get_validates_path(self) -> None:
        idx = DigestIndex((entry("a"),))
        with self.assertRaises(DigestIndexError):
            idx.get("../a")

    def test_from_records_builds_index(self) -> None:
        idx = DigestIndex.from_records(
            [{"path": "b", "sha256": H_B, "size": 4}, {"path": "a", "sha256": H_A, "size": 5, "mode": 0o755}]
        )
        self.assertEqual(idx.paths(), ("a", "b"))
        self.assertEqual(idx.get("a").mode, 0o755)  # type: ignore[union-attr]
        self.assertEqual(idx.get("b").mode, 0o644)  # type: ignore[union-attr]

    def test_from_records_empty_iterable(self) -> None:
        self.assertEqual(len(DigestIndex.from_records([])), 0)

    def test_from_records_rejects_non_mapping_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([["a", H_A, 1]])

    def test_from_records_rejects_missing_key(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([{"path": "a", "sha256": H_A}])

    def test_from_records_rejects_unknown_key(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([{"path": "a", "sha256": H_A, "size": 1, "extra": 1}])

    def test_from_records_rejects_mapping_as_records(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records({"path": "a"})  # type: ignore[arg-type]

    def test_from_records_rejects_none_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([None])  # type: ignore[list-item]

    def test_from_records_validates_values(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([{"path": "a", "sha256": H_A, "size": "5"}])


class TestCanonicalText(unittest.TestCase):
    def test_text_format_one_line_per_entry(self) -> None:
        idx = DigestIndex((entry("b", H_B, 4, 0o600), entry("a", H_A, 5, 0o755)))
        self.assertEqual(
            idx.to_text(),
            f"{H_A}  0755  5  a\n{H_B}  0600  4  b\n",
        )

    def test_path_with_spaces_is_kept(self) -> None:
        idx = DigestIndex((entry("my file  x"),))
        self.assertIn("  my file  x\n", idx.to_text())

    def test_round_trip(self) -> None:
        idx = DigestIndex((entry("a/b c", H_A, 5, 0o700), entry("z", H_EMPTY, 0)))
        self.assertEqual(parse_index_text(idx.to_text()), idx)

    def test_round_trip_path_with_form_feed(self) -> None:
        idx = DigestIndex((entry("a\x0cb"),))
        self.assertEqual(parse_index_text(idx.to_text()), idx)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(len(parse_index_text("")), 0)

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(b"")  # type: ignore[arg-type]

    def test_parse_rejects_missing_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A}  0644  5  a")

    def test_parse_rejects_wrong_field_count(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A} 0644 5 a\n")

    def test_parse_rejects_bad_mode_text(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A}  644  5  a\n")

    def test_parse_rejects_non_octal_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A}  0698  5  a\n")

    def test_parse_rejects_signed_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A}  0644  +5  a\n")

    def test_parse_rejects_leading_zero_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A}  0644  05  a\n")

    def test_parse_rejects_bad_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{'G' * 64}  0644  5  a\n")

    def test_parse_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index_text(f"{H_A}  0644  5  a\n{H_B}  0644  4  a\n")


class TestBuildIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        idx = build_index(self.root)
        self.assertEqual(len(idx), 0)

    def test_indexes_nested_files_with_posix_paths(self) -> None:
        self.write("src/app/main.py", b"alpha")
        self.write("README.md", b"beta")
        idx = build_index(self.root)
        self.assertEqual(idx.paths(), ("README.md", "src/app/main.py"))
        e = idx.get("src/app/main.py")
        self.assertEqual(e.sha256, H_A)  # type: ignore[union-attr]
        self.assertEqual(e.size, 5)  # type: ignore[union-attr]

    def test_accepts_str_root(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_index(str(self.root)).paths(), ("a.txt",))

    def test_empty_file_hashes_to_empty_digest(self) -> None:
        self.write("empty", b"")
        e = build_index(self.root).get("empty")
        self.assertEqual((e.sha256, e.size), (H_EMPTY, 0))  # type: ignore[union-attr]

    def test_mode_bits_recorded(self) -> None:
        self.write("run.sh", b"alpha", mode=0o755)
        self.assertEqual(build_index(self.root).get("run.sh").mode, 0o755)  # type: ignore[union-attr]

    def test_ignore_by_base_name_glob(self) -> None:
        self.write("a.pyc", b"alpha")
        self.write("a.py", b"beta")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("a.py",))

    def test_ignore_by_relative_path_glob(self) -> None:
        self.write("docs/build/out.txt", b"alpha")
        self.write("docs/keep.txt", b"beta")
        idx = build_index(self.root, ignore=["docs/build/*"])
        self.assertEqual(idx.paths(), ("docs/keep.txt",))

    def test_ignored_directory_is_pruned(self) -> None:
        self.write("cache/deep/x.bin", b"alpha")
        self.write("keep.txt", b"beta")
        self.assertEqual(build_index(self.root, ignore=["cache"]).paths(), ("keep.txt",))

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("A.PYC", b"alpha")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("A.PYC",))

    def test_ignore_accepts_generator(self) -> None:
        self.write("a.log", b"alpha")
        self.write("b.txt", b"beta")
        idx = build_index(self.root, ignore=(g for g in ["*.log"]))
        self.assertEqual(idx.paths(), ("b.txt",))

    def test_ignore_rejects_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.log")  # type: ignore[arg-type]

    def test_ignore_rejects_non_string_item(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]

    def test_ignore_rejects_empty_glob(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_rejects_nul_glob(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\x00"])

    def test_ignore_rejects_none(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=None)  # type: ignore[arg-type]

    def test_root_must_exist(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        f = self.write("file.txt")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    def test_root_type_checked(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(123)  # type: ignore[arg-type]

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        target = self.write("real.txt", b"alpha")
        try:
            os.symlink(target, self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("cannot create symlinks")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    def test_hash_file_matches_sha256(self) -> None:
        path = self.write("big.bin", b"x" * (CHUNK_SIZE + 17))
        self.assertEqual(hash_file(path), hashlib.sha256(b"x" * (CHUNK_SIZE + 17)).hexdigest())

    def test_hash_file_missing_raises(self) -> None:
        with self.assertRaises(DigestIndexError):
            hash_file(self.root / "nope")

    def test_hash_file_rejects_bytes_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            hash_file(b"x")  # type: ignore[arg-type]

    def test_build_is_deterministic(self) -> None:
        self.write("b/x", b"alpha")
        self.write("a", b"beta")
        self.assertEqual(build_index(self.root).to_text(), build_index(self.root).to_text())


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        idx = DigestIndex((entry("a"),))
        d = diff_indexes(idx, idx)
        self.assertTrue(d.is_clean)
        self.assertEqual(d, DigestDiff())

    def test_two_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added(self) -> None:
        d = diff_indexes(DigestIndex(), DigestIndex((entry("a", H_A),)))
        self.assertEqual(d.added, ("a",))
        self.assertFalse(d.is_clean)

    def test_removed(self) -> None:
        d = diff_indexes(DigestIndex((entry("a", H_A),)), DigestIndex())
        self.assertEqual(d.removed, ("a",))

    def test_modified_when_digest_differs(self) -> None:
        d = diff_indexes(DigestIndex((entry("a", H_A),)), DigestIndex((entry("a", H_B),)))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.renamed, ())

    def test_mode_change_ignored_by_default(self) -> None:
        old = DigestIndex((entry("a", mode=0o644),))
        new = DigestIndex((entry("a", mode=0o755),))
        self.assertTrue(diff_indexes(old, new).is_clean)

    def test_mode_change_reported_with_check_modes(self) -> None:
        old = DigestIndex((entry("a", mode=0o644),))
        new = DigestIndex((entry("a", mode=0o755),))
        d = diff_indexes(old, new, check_modes=True)
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())

    def test_modified_file_not_also_reported_as_mode_change(self) -> None:
        old = DigestIndex((entry("a", H_A, mode=0o644),))
        new = DigestIndex((entry("a", H_B, mode=0o755),))
        d = diff_indexes(old, new, check_modes=True)
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())

    def test_rename_detected_by_digest_and_size(self) -> None:
        old = DigestIndex((entry("old.txt", H_A, 5),))
        new = DigestIndex((entry("new.txt", H_A, 5),))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_same_digest_different_size_is_not_rename(self) -> None:
        old = DigestIndex((entry("old", H_A, 5),))
        new = DigestIndex((entry("new", H_A, 6),))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.removed, ("old",))
        self.assertEqual(d.added, ("new",))

    def test_duplicate_contents_pair_in_sorted_order(self) -> None:
        old = DigestIndex((entry("x1", H_A), entry("x2", H_A)))
        new = DigestIndex((entry("y2", H_A), entry("y1", H_A), entry("x3", H_A)))
        d = diff_indexes(old, new)
        # Removed paths and added paths are each taken in sorted order.
        self.assertEqual(
            d.renamed,
            (RenamePair("x1", "x3", H_A), RenamePair("x2", "y1", H_A)),
        )
        self.assertEqual(d.added, ("y2",))
        self.assertEqual(d.removed, ())

    def test_unpaired_duplicate_stays_removed(self) -> None:
        old = DigestIndex((entry("p", H_A), entry("q", H_A)))
        new = DigestIndex((entry("r", H_A),))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("p", "r", H_A),))
        self.assertEqual(d.removed, ("q",))

    def test_rename_plus_modification_plus_add_and_remove(self) -> None:
        old = DigestIndex((entry("keep", H_A), entry("gone", H_B), entry("moved", H_C), entry("edit", H_A)))
        new = DigestIndex((entry("keep", H_A), entry("edit", H_B), entry("moved2", H_C), entry("fresh", H_EMPTY, 0)))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("moved", "moved2", H_C),))
        self.assertEqual(d.modified, ("edit",))
        self.assertEqual(d.removed, ("gone",))
        self.assertEqual(d.added, ("fresh",))

    def test_diff_is_deterministic(self) -> None:
        old = DigestIndex((entry("a", H_A), entry("b", H_B)))
        new = DigestIndex((entry("c", H_A), entry("d", H_B)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_rejects_non_index_old(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]

    def test_rejects_non_index_new(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_rejects_non_bool_check_modes(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), DigestIndex(), check_modes=1)  # type: ignore[arg-type]

    def test_rejects_string_check_modes(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), DigestIndex(), check_modes="yes")  # type: ignore[arg-type]

    def test_diff_is_immutable(self) -> None:
        d = diff_indexes(DigestIndex(), DigestIndex((entry("a"),)))
        with self.assertRaises(AttributeError):
            d.added = ()  # type: ignore[misc]


class TestDiffOfBuiltIndexes(TempTreeCase):
    def test_end_to_end_rename_and_mode_change(self) -> None:
        self.write("a.txt", b"alpha", mode=0o644)
        before = build_index(self.root)
        (self.root / "a.txt").rename(self.root / "b.txt")
        os.chmod(self.root / "b.txt", 0o600)
        after = build_index(self.root)
        d = diff_indexes(before, after, check_modes=True)
        self.assertEqual(d.renamed, (RenamePair("a.txt", "b.txt", H_A),))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual(d.added, ())

    def test_end_to_end_modified_file(self) -> None:
        self.write("a.txt", b"alpha")
        before = build_index(self.root)
        self.write("a.txt", b"beta")
        d = diff_indexes(before, build_index(self.root))
        self.assertEqual(d.modified, ("a.txt",))


class TestModuleSurface(unittest.TestCase):
    def test_public_names_exported(self) -> None:
        import repo_ready.d29a_digest_index_120 as mod

        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)


if __name__ == "__main__":
    unittest.main()
