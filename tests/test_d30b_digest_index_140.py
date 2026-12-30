import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_140 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    build_index_from_records,
    diff_indexes,
    index_digest,
    is_ignored,
)

H1 = hashlib.sha256(b"one").hexdigest()
H2 = hashlib.sha256(b"two").hexdigest()
H3 = hashlib.sha256(b"three").hexdigest()


def entry(path: str, sha: str = H1, size: int = 3, mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha, size=size, mode=mode)


def record(path: str, sha: str = H1, size: int = 3, mode: int = 0o644) -> dict:
    return {"path": path, "sha256": sha, "size": size, "mode": mode}


def index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(entries=tuple(sorted(entries, key=lambda e: e.path)))


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "tree"
        self.root.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int | None = None) -> Path:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if mode is not None:
            os.chmod(target, mode)
        return target


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_keeps_fields(self) -> None:
        e = FileEntry(path="a/b.txt", sha256=H1, size=0, mode=0o755)
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a/b.txt", H1, 0, 0o755))

    def test_default_mode_is_644(self) -> None:
        self.assertEqual(FileEntry(path="a", sha256=H1, size=1).mode, 0o644)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path=["a"], sha256=H1, size=1)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="", sha256=H1, size=1)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="/etc/passwd", sha256=H1, size=1)

    def test_rejects_drive_letter_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="C:x", sha256=H1, size=1)

    def test_rejects_parent_traversal(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a/../b", sha256=H1, size=1)

    def test_rejects_dot_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a/./b", sha256=H1, size=1)

    def test_rejects_empty_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a//b", sha256=H1, size=1)

    def test_rejects_trailing_slash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a/", sha256=H1, size=1)

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a\\b", sha256=H1, size=1)

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a\x00b", sha256=H1, size=1)

    def test_rejects_lone_surrogate_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a\udcff", sha256=H1, size=1)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path="a", sha256=bytes.fromhex(H1), size=1)  # type: ignore[arg-type]

    def test_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1.upper(), size=1)

    def test_rejects_short_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1[:-1], size=1)

    def test_rejects_digest_with_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1 + "\n", size=1)

    def test_rejects_non_int_size(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path="a", sha256=H1, size="3")  # type: ignore[arg-type]

    def test_rejects_bool_size(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path="a", sha256=H1, size=True)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1, size=-1)

    def test_accepts_huge_size_without_overflow(self) -> None:
        self.assertEqual(FileEntry(path="a", sha256=H1, size=10**30).size, 10**30)

    def test_rejects_non_int_mode(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path="a", sha256=H1, size=1, mode=0.5)  # type: ignore[arg-type]

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(path="a", sha256=H1, size=1, mode=True)  # type: ignore[arg-type]

    def test_rejects_mode_above_7777(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1, size=1, mode=0o10000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1, size=1, mode=-1)

    def test_rejects_huge_mode_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H1, size=1, mode=10**30)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(list(idx), [])
        self.assertIsNone(idx.get("a"))

    def test_iteration_and_lookup(self) -> None:
        idx = index(entry("a"), entry("b", sha=H2))
        self.assertEqual([e.path for e in idx], ["a", "b"])
        self.assertEqual(idx.get("b").sha256, H2)
        self.assertIsNone(idx.get("c"))

    def test_get_validates_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex().get("../x")
        with self.assertRaises(TypeError):
            DigestIndex().get(None)  # type: ignore[arg-type]

    def test_rejects_list_entries(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(entries=[entry("a")])  # type: ignore[arg-type]

    def test_rejects_non_entry_members(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(entries=(record("a"),))  # type: ignore[arg-type]

    def test_rejects_unsorted_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(entry("b"), entry("a")))

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(entry("a"), entry("a", sha=H2)))

    def test_rejects_unsupported_algorithm(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(algorithm="md5")

    def test_rejects_non_str_algorithm(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(algorithm=b"sha256")  # type: ignore[arg-type]


class TestIsIgnored(unittest.TestCase):
    def test_no_patterns_ignores_nothing(self) -> None:
        self.assertFalse(is_ignored("a/b.txt"))

    def test_star_suffix_matches_basename_at_any_depth(self) -> None:
        self.assertTrue(is_ignored("x/y/mod.pyc", ["*.pyc"]))
        self.assertFalse(is_ignored("x/y/mod.py", ["*.pyc"]))

    def test_directory_name_ignores_its_contents(self) -> None:
        self.assertTrue(is_ignored("pkg/__pycache__/a.pyc", ["__pycache__"]))

    def test_anchored_glob_matches_full_path(self) -> None:
        self.assertTrue(is_ignored("build/out.bin", ["build/*.bin"]))
        self.assertFalse(is_ignored("src/build/out.bin", ["build/*.bin"]))

    def test_anchored_directory_prefix(self) -> None:
        self.assertTrue(is_ignored("build/a/b.txt", ["build"]))
        self.assertFalse(is_ignored("src/build/b.txt", ["build/a"]))

    def test_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("README.md", ["readme.md"]))

    def test_rejects_str_as_pattern_collection(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", "*.txt")  # type: ignore[arg-type]

    def test_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", [1])  # type: ignore[list-item]

    def test_rejects_empty_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", [""])

    def test_rejects_absolute_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ["/tmp/*"])

    def test_rejects_nul_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ["a\x00"])

    def test_rejects_invalid_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", [])

    def test_rejects_non_iterable_ignore(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", 5)  # type: ignore[arg-type]


class TestBuildIndex(TempTree):
    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_hashes_files_with_relative_posix_paths(self) -> None:
        self.write("b.txt", b"two")
        self.write("sub/a.txt", b"one")
        idx = build_index(str(self.root))
        self.assertEqual([e.path for e in idx], ["b.txt", "sub/a.txt"])
        self.assertEqual(idx.get("b.txt").sha256, H2)
        self.assertEqual(idx.get("sub/a.txt").sha256, H1)
        self.assertEqual(idx.get("sub/a.txt").size, 3)

    def test_accepts_path_object(self) -> None:
        self.write("a", b"one")
        self.assertEqual(len(build_index(self.root)), 1)

    def test_empty_file_has_zero_size(self) -> None:
        self.write("empty", b"")
        e = build_index(self.root).get("empty")
        self.assertEqual(e.size, 0)
        self.assertEqual(e.sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * 65536 + 7)
        self.write("big", data)
        e = build_index(self.root).get("big")
        self.assertEqual(e.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(e.size, len(data))

    def test_mode_reflects_executable_bit(self) -> None:
        self.write("run.sh", b"one", mode=0o755)
        self.write("plain", b"one", mode=0o644)
        idx = build_index(self.root)
        self.assertEqual(idx.get("run.sh").mode, 0o755)
        self.assertEqual(idx.get("plain").mode, 0o644)

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"one")
        self.write("skip.pyc", b"two")
        self.write("cache/x.txt", b"three")
        idx = build_index(self.root, ignore=["*.pyc", "cache"])
        self.assertEqual([e.path for e in idx], ["keep.py"])

    def test_ignored_directory_is_not_read(self) -> None:
        self.write("cache/x.txt", b"three")
        os.chmod(self.root / "cache", 0)
        try:
            idx = build_index(self.root, ignore=["cache"])
        finally:
            os.chmod(self.root / "cache", 0o755)
        self.assertEqual(len(idx), 0)

    def test_result_is_independent_of_creation_order(self) -> None:
        self.write("z", b"one")
        self.write("a", b"two")
        self.write("m/n", b"three")
        first = build_index(self.root)
        second = build_index(self.root)
        self.assertEqual(first, second)
        self.assertEqual([e.path for e in first], ["a", "m/n", "z"])

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_is_rejected(self) -> None:
        self.write("f", b"one")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    def test_empty_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("")

    def test_nul_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("a\x00b")

    def test_non_path_root_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(42)  # type: ignore[arg-type]

    def test_string_ignore_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_non_str_ignore_member_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[None])  # type: ignore[list-item]

    def test_unsafe_ignore_glob_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["/abs/x"])

    def test_symlink_file_is_rejected(self) -> None:
        self.write("real", b"one")
        try:
            os.symlink(self.root / "real", self.root / "link")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_symlink_directory_is_rejected(self) -> None:
        target = Path(self._tmp.name) / "outside"
        target.mkdir()
        try:
            os.symlink(target, self.root / "linked")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_ignored_symlink_is_not_an_error(self) -> None:
        self.write("real", b"one")
        try:
            os.symlink(self.root / "real", self.root / "link.skip")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        idx = build_index(self.root, ignore=["*.skip"])
        self.assertEqual([e.path for e in idx], ["real"])


class TestBuildIndexFromRecords(unittest.TestCase):
    def test_empty_iterable_gives_empty_index(self) -> None:
        self.assertEqual(build_index_from_records([]), DigestIndex())

    def test_sorts_records_by_path(self) -> None:
        idx = build_index_from_records([record("b"), record("a", sha=H2)])
        self.assertEqual([e.path for e in idx], ["a", "b"])
        self.assertEqual(idx.get("a").sha256, H2)

    def test_accepts_generator(self) -> None:
        idx = build_index_from_records(record(p) for p in ["x", "y"])
        self.assertEqual(len(idx), 2)

    def test_rejects_mapping_instead_of_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_records(record("a"))  # type: ignore[arg-type]

    def test_rejects_string_instead_of_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_records("abc")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_records(5)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_records([["a", H1, 1, 0o644]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_records([None])  # type: ignore[list-item]

    def test_rejects_non_str_record_key(self) -> None:
        bad = {1: "x", **record("a")}
        with self.assertRaises(TypeError):
            build_index_from_records([bad])

    def test_rejects_missing_field(self) -> None:
        bad = record("a")
        del bad["size"]
        with self.assertRaises(DigestIndexError):
            build_index_from_records([bad])

    def test_rejects_unknown_field(self) -> None:
        bad = record("a")
        bad["extra"] = 1
        with self.assertRaises(DigestIndexError):
            build_index_from_records([bad])

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_records([record("a"), record("a", sha=H2)])

    def test_rejects_bad_field_types(self) -> None:
        with self.assertRaises(TypeError):
            build_index_from_records([record("a", size=None)])  # type: ignore[arg-type]

    def test_rejects_bad_field_values(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_records([record("a", sha="zz")])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        idx = index(entry("a"), entry("b", sha=H2))
        diff = diff_indexes(idx, idx)
        self.assertTrue(diff.is_clean)
        self.assertEqual(diff, IndexDiff())

    def test_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_and_removed(self) -> None:
        old = index(entry("a"), entry("gone", sha=H2))
        new = index(entry("a"), entry("new", sha=H3))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("a", sha=H2)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added + diff.removed + diff.mode_changed, ())

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(index(entry("run")), index(entry("run", mode=0o755)))
        self.assertEqual(diff.mode_changed, ("run",))
        self.assertEqual(diff.modified, ())

    def test_content_and_mode_change_report_both(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("a", sha=H2, mode=0o755)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_pairs_identical_content(self) -> None:
        diff = diff_indexes(index(entry("old.txt")), index(entry("new.txt")))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H1),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled_reports_add_and_remove(self) -> None:
        diff = diff_indexes(index(entry("old.txt")), index(entry("new.txt")), detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new.txt",))
        self.assertEqual(diff.removed, ("old.txt",))

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes(index(entry("a", size=3)), index(entry("b", size=4)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))

    def test_rename_requires_same_mode(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("b", mode=0o755)))
        self.assertEqual(diff.renamed, ())

    def test_rename_pairing_is_deterministic_for_duplicates(self) -> None:
        old = index(entry("a"), entry("b"))
        new = index(entry("x"), entry("y"))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a", "x", H1), RenamePair("b", "y", H1)),
        )

    def test_extra_duplicate_stays_added(self) -> None:
        old = index(entry("a"))
        new = index(entry("x"), entry("y"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "x", H1),))
        self.assertEqual(diff.added, ("y",))

    def test_extra_duplicate_removed_stays_removed(self) -> None:
        old = index(entry("a"), entry("b"))
        new = index(entry("x"))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "x", H1),))
        self.assertEqual(diff.removed, ("b",))

    def test_rename_and_modify_are_separate(self) -> None:
        old = index(entry("a", sha=H1), entry("m", sha=H2))
        new = index(entry("b", sha=H1), entry("m", sha=H3))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H1),))
        self.assertEqual(diff.modified, ("m",))

    def test_diff_is_order_stable(self) -> None:
        old = index(entry("p"), entry("q", sha=H2))
        new = index(entry("r", sha=H2), entry("s"))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_rejects_non_index_arguments(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_rejects_non_bool_detect_renames(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), DigestIndex(), detect_renames=1)  # type: ignore[arg-type]


class TestIndexDigest(unittest.TestCase):
    def test_empty_index_digest_is_stable(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"[]").hexdigest())

    def test_digest_is_deterministic_and_hex(self) -> None:
        idx = index(entry("a"), entry("b", sha=H2))
        digest = index_digest(idx)
        self.assertEqual(digest, index_digest(idx))
        self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")

    def test_digest_changes_with_content(self) -> None:
        self.assertNotEqual(index_digest(index(entry("a"))), index_digest(index(entry("a", sha=H2))))

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(index_digest(index(entry("a"))), index_digest(index(entry("a", mode=0o600))))

    def test_digest_changes_with_path(self) -> None:
        self.assertNotEqual(index_digest(index(entry("a"))), index_digest(index(entry("b"))))

    def test_equal_indexes_from_records_share_digest(self) -> None:
        a = build_index_from_records([record("b"), record("a")])
        b = build_index_from_records([record("a"), record("b")])
        self.assertEqual(index_digest(a), index_digest(b))

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            index_digest([entry("a")])  # type: ignore[arg-type]


class TestDataclasses(unittest.TestCase):
    def test_rename_pair_fields(self) -> None:
        pair = RenamePair(old_path="a", new_path="b", sha256=H1)
        self.assertEqual((pair.old_path, pair.new_path, pair.sha256), ("a", "b", H1))

    def test_file_entry_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            entry("a").path = "b"  # type: ignore[misc]

    def test_index_diff_clean_property(self) -> None:
        self.assertTrue(IndexDiff().is_clean)
        self.assertFalse(IndexDiff(mode_changed=("a",)).is_clean)
        self.assertFalse(IndexDiff(renamed=(RenamePair("a", "b", H1),)).is_clean)


if __name__ == "__main__":
    unittest.main()
