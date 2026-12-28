import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_040 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    index_directory,
    is_ignored,
)

SHA_A = hashlib.sha256(b"alpha").hexdigest()
SHA_B = hashlib.sha256(b"beta").hexdigest()
SHA_C = hashlib.sha256(b"gamma").hexdigest()


def entry(path: str, sha: str = SHA_A, size: int = 5, mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha, size=size, mode=mode)


def index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(entries=tuple(sorted(entries, key=lambda e: e.path)))


class TestFileRecordValidation(unittest.TestCase):
    def test_valid_record_is_accepted(self) -> None:
        record = FileRecord("src/a.py", b"x", 0o755)
        self.assertEqual(record.mode, 0o755)

    def test_default_mode_is_0644(self) -> None:
        self.assertEqual(FileRecord("a", b"").mode, 0o644)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(b"a", b"")  # type: ignore[arg-type]

    def test_data_must_be_bytes_not_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", "text")  # type: ignore[arg-type]

    def test_data_must_be_bytes_not_bytearray(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", bytearray(b"x"))  # type: ignore[arg-type]

    def test_mode_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", b"", True)  # type: ignore[arg-type]

    def test_mode_must_be_int_not_float(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", b"", 420.0)  # type: ignore[arg-type]

    def test_mode_above_maximum_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", b"", 0o10000)

    def test_huge_mode_integer_is_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", b"", 10**400)

    def test_negative_mode_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", b"", -1)

    def test_mode_boundaries_accepted(self) -> None:
        self.assertEqual(FileRecord("a", b"", 0).mode, 0)
        self.assertEqual(FileRecord("a", b"", 0o7777).mode, 0o7777)


class TestPathValidation(unittest.TestCase):
    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("", b"")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("/etc/passwd", b"")

    def test_parent_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a/../b", b"")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("./a", b"")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a//b", b"")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a/", b"")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a\\b", b"")

    def test_newline_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a\nb", b"")

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a\x00b", b"")

    def test_del_character_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a\x7fb", b"")

    def test_path_with_spaces_and_unicode_accepted(self) -> None:
        self.assertEqual(FileRecord("docs/naïve file.md", b"").path, "docs/naïve file.md")

    def test_dotfile_name_accepted(self) -> None:
        self.assertEqual(FileRecord(".gitignore", b"").path, ".gitignore")


class TestFileEntryAndIndexValidation(unittest.TestCase):
    def test_sha256_must_be_64_chars(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "abc", 0, 0o644)

    def test_sha256_must_be_lowercase_hex(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", SHA_A.upper(), 0, 0o644)

    def test_sha256_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", bytes.fromhex(SHA_A), 0, 0o644)  # type: ignore[arg-type]

    def test_size_must_be_non_negative(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", SHA_A, -1, 0o644)

    def test_size_must_be_int_not_float(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", SHA_A, 1.0, 0o644)  # type: ignore[arg-type]

    def test_huge_size_is_accepted_without_overflow(self) -> None:
        self.assertEqual(FileEntry("a", SHA_A, 10**30, 0o644).size, 10**30)

    def test_index_entries_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(entries=[entry("a")])  # type: ignore[arg-type]

    def test_index_entries_must_hold_file_entries(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(entries=(("a", SHA_A),))  # type: ignore[arg-type]

    def test_index_rejects_unsorted_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(entry("b"), entry("a")))

    def test_index_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(entry("a"), entry("a", sha=SHA_B)))

    def test_empty_index_is_valid(self) -> None:
        empty = DigestIndex()
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.to_manifest(), "")

    def test_get_returns_none_for_missing_path(self) -> None:
        self.assertIsNone(DigestIndex().get("missing"))

    def test_get_validates_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex().get("../x")

    def test_get_returns_entry(self) -> None:
        self.assertEqual(index(entry("a")).get("a"), entry("a"))


class TestBuildIndex(unittest.TestCase):
    def test_empty_records_give_empty_index(self) -> None:
        self.assertEqual(build_index([]), DigestIndex())

    def test_entries_are_sorted_by_path(self) -> None:
        idx = build_index([FileRecord("z", b"1"), FileRecord("a", b"2"), FileRecord("m/n", b"3")])
        self.assertEqual(idx.paths(), ("a", "m/n", "z"))

    def test_sha256_and_size_are_computed(self) -> None:
        idx = build_index([FileRecord("a", b"alpha")])
        self.assertEqual(idx.entries[0].sha256, SHA_A)
        self.assertEqual(idx.entries[0].size, 5)

    def test_empty_content_has_known_digest(self) -> None:
        idx = build_index([FileRecord("empty", b"")])
        self.assertEqual(idx.entries[0].sha256, hashlib.sha256(b"").hexdigest())
        self.assertEqual(idx.entries[0].size, 0)

    def test_mode_is_carried_over(self) -> None:
        idx = build_index([FileRecord("run.sh", b"#!", 0o755)])
        self.assertEqual(idx.entries[0].mode, 0o755)

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        a = build_index([FileRecord("a", b"1"), FileRecord("b", b"2")])
        b = build_index([FileRecord("b", b"2"), FileRecord("a", b"1")])
        self.assertEqual(a, b)
        self.assertEqual(a.digest(), b.digest())

    def test_duplicate_records_are_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([FileRecord("a", b"1"), FileRecord("a", b"2")])

    def test_records_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index("abc")  # type: ignore[arg-type]

    def test_records_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            build_index({"a": b"x"})  # type: ignore[arg-type]

    def test_record_element_must_be_file_record(self) -> None:
        with self.assertRaises(TypeError):
            build_index([("a", b"x")])  # type: ignore[list-item]

    def test_unhashable_element_gives_type_error_not_hash_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index([["a", b"x"]])  # type: ignore[list-item]

    def test_ignored_records_are_dropped(self) -> None:
        idx = build_index([FileRecord("a.py", b"1"), FileRecord("a.pyc", b"2")], ["*.pyc"])
        self.assertEqual(idx.paths(), ("a.py",))

    def test_ignored_duplicate_does_not_count_as_duplicate(self) -> None:
        idx = build_index([FileRecord("x.log", b"1"), FileRecord("x.log", b"2")], ["*.log"])
        self.assertEqual(len(idx), 0)

    def test_ignore_globs_must_be_sequence_of_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index([], [1])  # type: ignore[list-item]

    def test_ignore_globs_cannot_be_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            build_index([], "*.pyc")  # type: ignore[arg-type]

    def test_empty_ignore_glob_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([], [""])

    def test_ignore_glob_with_control_char_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([], ["*.py\n"])

    def test_none_ignore_globs_means_no_ignores(self) -> None:
        self.assertEqual(len(build_index([FileRecord("a", b"")], None)), 1)

    def test_default_ignore_globs_ignore_nothing(self) -> None:
        self.assertEqual(len(build_index([FileRecord("a", b"")])), 1)


class TestIsIgnored(unittest.TestCase):
    def test_basename_glob_matches_nested_component(self) -> None:
        self.assertTrue(is_ignored("a/b/c.pyc", ["*.pyc"]))

    def test_basename_glob_matches_directory_component(self) -> None:
        self.assertTrue(is_ignored("build/out/x.txt", ["build"]))

    def test_no_match_returns_false(self) -> None:
        self.assertFalse(is_ignored("src/x.py", ["*.pyc"]))

    def test_slash_glob_matches_full_path(self) -> None:
        self.assertTrue(is_ignored("docs/a.md", ["docs/*.md"]))

    def test_slash_glob_does_not_match_other_directory(self) -> None:
        self.assertFalse(is_ignored("src/docs/a.md", ["docs/*.md"]))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_empty_glob_list_ignores_nothing(self) -> None:
        self.assertFalse(is_ignored("a", []))

    def test_accepts_generator_of_globs(self) -> None:
        self.assertTrue(is_ignored("a.pyc", (g for g in ["*.pyc"])))

    def test_invalid_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", ["*"])

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored(None, ["*"])  # type: ignore[arg-type]

    def test_globs_must_not_be_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", "*")  # type: ignore[arg-type]


class TestIndexDirectory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        os.chmod(target, mode)

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(index_directory(self.root), DigestIndex())

    def test_indexes_nested_files_with_posix_paths(self) -> None:
        self._write("b/two.txt", b"beta")
        self._write("a.txt", b"alpha", 0o600)
        idx = index_directory(self.root)
        self.assertEqual(idx.paths(), ("a.txt", "b/two.txt"))
        self.assertEqual(idx.get("a.txt").sha256, SHA_A)
        self.assertEqual(idx.get("a.txt").mode, 0o600)

    def test_directory_index_matches_memory_index(self) -> None:
        self._write("x/y.txt", b"alpha", 0o755)
        from_disk = index_directory(self.root)
        from_memory = build_index([FileRecord("x/y.txt", b"alpha", 0o755)])
        self.assertEqual(from_disk, from_memory)

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self._write("keep.py", b"1")
        self._write("cache/junk.py", b"2")
        self._write("sub/__pycache__/x.pyc", b"3")
        idx = index_directory(self.root, ["cache", "*.pyc"])
        self.assertEqual(idx.paths(), ("keep.py",))

    def test_root_must_exist(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_directory(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        self._write("file.txt", b"1")
        with self.assertRaises(DigestIndexError):
            index_directory(self.root / "file.txt")

    def test_root_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            index_directory(123)  # type: ignore[arg-type]

    def test_root_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            index_directory(os.fsencode(str(self.root)))  # type: ignore[arg-type]

    def test_symlink_file_is_rejected(self) -> None:
        self._write("real.txt", b"1")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        with self.assertRaises(DigestIndexError):
            index_directory(self.root)

    def test_symlink_directory_is_rejected(self) -> None:
        self._write("real/x.txt", b"1")
        try:
            os.symlink(self.root / "real", self.root / "link")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        with self.assertRaises(DigestIndexError):
            index_directory(self.root)

    def test_ignored_symlink_is_not_read(self) -> None:
        self._write("real.txt", b"1")
        try:
            os.symlink(self.root / "real.txt", self.root / "skip.lnk")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported here")
        idx = index_directory(self.root, ["*.lnk"])
        self.assertEqual(idx.paths(), ("real.txt",))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_have_empty_diff(self) -> None:
        idx = index(entry("a"), entry("b", sha=SHA_B))
        diff = diff_indexes(idx, idx)
        self.assertTrue(diff.is_empty)
        self.assertEqual(diff, IndexDiff())

    def test_two_empty_indexes_have_empty_diff(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added_path(self) -> None:
        diff = diff_indexes(DigestIndex(), index(entry("a")))
        self.assertEqual(diff.added, ("a",))
        self.assertFalse(diff.is_empty)

    def test_removed_path(self) -> None:
        diff = diff_indexes(index(entry("a", sha=SHA_B)), DigestIndex())
        self.assertEqual(diff.removed, ("a",))

    def test_modified_content(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("a", sha=SHA_B)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_mode_change_reported(self) -> None:
        diff = diff_indexes(index(entry("a", mode=0o644)), index(entry("a", mode=0o755)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_check_disabled(self) -> None:
        diff = diff_indexes(index(entry("a", mode=0o644)), index(entry("a", mode=0o755)), check_mode=False)
        self.assertEqual(diff.mode_changed, ())
        self.assertTrue(diff.is_empty)

    def test_content_and_mode_change_is_both_modified_and_mode_changed(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("a", sha=SHA_B, mode=0o600)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_check_mode_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), check_mode=1)  # type: ignore[arg-type]

    def test_old_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]

    def test_new_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_rename_is_paired_by_identical_content(self) -> None:
        old = index(entry("old.txt", sha=SHA_C))
        new = index(entry("new.txt", sha=SHA_C))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", SHA_C, False),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_mode_change_is_flagged(self) -> None:
        old = index(entry("old.sh", sha=SHA_C, mode=0o644))
        new = index(entry("new.sh", sha=SHA_C, mode=0o755))
        diff = diff_indexes(old, new)
        self.assertTrue(diff.renamed[0].mode_changed)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_mode_flag_respects_check_mode(self) -> None:
        old = index(entry("old.sh", sha=SHA_C, mode=0o644))
        new = index(entry("new.sh", sha=SHA_C, mode=0o755))
        self.assertFalse(diff_indexes(old, new, check_mode=False).renamed[0].mode_changed)

    def test_rename_pairing_is_one_to_one(self) -> None:
        old = index(entry("a", sha=SHA_C), entry("b", sha=SHA_C))
        new = index(entry("x", sha=SHA_C))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.renamed), 1)
        self.assertEqual(diff.renamed[0].old_path, "a")
        self.assertEqual(diff.renamed[0].new_path, "x")
        self.assertEqual(diff.removed, ("b",))
        self.assertEqual(diff.added, ())

    def test_multiple_renames_pair_in_sorted_order(self) -> None:
        old = index(entry("b", sha=SHA_C), entry("a", sha=SHA_C))
        new = index(entry("y", sha=SHA_C), entry("x", sha=SHA_C))
        pairs = diff_indexes(old, new).renamed
        self.assertEqual([(p.old_path, p.new_path) for p in pairs], [("a", "x"), ("b", "y")])

    def test_different_content_is_not_a_rename(self) -> None:
        diff = diff_indexes(index(entry("a", sha=SHA_B)), index(entry("b", sha=SHA_C)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.added, ("b",))

    def test_rename_pairs_are_sorted_by_old_path(self) -> None:
        old = index(entry("z", sha=SHA_B), entry("m", sha=SHA_C))
        new = index(entry("q", sha=SHA_B), entry("r", sha=SHA_C))
        renamed = diff_indexes(old, new).renamed
        self.assertEqual([p.old_path for p in renamed], ["m", "z"])

    def test_diff_is_deterministic(self) -> None:
        old = index(entry("a"), entry("c", sha=SHA_C), entry("d", sha=SHA_B))
        new = index(entry("b"), entry("e", sha=SHA_C), entry("d", sha=SHA_C))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_added_and_removed_lists_are_sorted(self) -> None:
        diff = diff_indexes(index(entry("z", sha=SHA_B), entry("y", sha=SHA_C)), DigestIndex())
        self.assertEqual(diff.removed, ("y", "z"))

    def test_diff_is_frozen(self) -> None:
        diff = IndexDiff()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]


class TestManifestAndDigest(unittest.TestCase):
    def test_manifest_line_layout(self) -> None:
        idx = build_index([FileRecord("a.txt", b"alpha", 0o755)])
        self.assertEqual(idx.to_manifest(), f"{SHA_A}  0755  5  a.txt\n")

    def test_manifest_sorted_and_deterministic(self) -> None:
        a = build_index([FileRecord("b", b"beta"), FileRecord("a", b"alpha")])
        b = build_index([FileRecord("a", b"alpha"), FileRecord("b", b"beta")])
        self.assertEqual(a.to_manifest(), b.to_manifest())
        self.assertTrue(a.to_manifest().endswith("  b\n"))

    def test_digest_is_sha256_of_manifest(self) -> None:
        idx = build_index([FileRecord("a", b"alpha")])
        self.assertEqual(idx.digest(), hashlib.sha256(idx.to_manifest().encode()).hexdigest())

    def test_digest_changes_with_content(self) -> None:
        a = build_index([FileRecord("a", b"alpha")])
        b = build_index([FileRecord("a", b"beta")])
        self.assertNotEqual(a.digest(), b.digest())

    def test_digest_changes_with_mode(self) -> None:
        a = build_index([FileRecord("a", b"alpha", 0o644)])
        b = build_index([FileRecord("a", b"alpha", 0o755)])
        self.assertNotEqual(a.digest(), b.digest())

    def test_empty_index_digest_is_sha256_of_empty_text(self) -> None:
        self.assertEqual(DigestIndex().digest(), hashlib.sha256(b"").hexdigest())


class TestPublicSurface(unittest.TestCase):
    def test_all_exports_exist(self) -> None:
        import repo_ready.d28f_digest_index_040 as mod

        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


if __name__ == "__main__":
    unittest.main()
