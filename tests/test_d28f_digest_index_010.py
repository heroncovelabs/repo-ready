import dataclasses
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_010 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, digest: str = DIGEST_A, mode: int = 0o644, size: int = 1) -> FileEntry:
    return FileEntry(path=path, sha256=digest, mode=mode, size=size)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"x", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


# --- FileEntry validation ------------------------------------------------------


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = FileEntry("src/a.py", DIGEST_A, 0o755, 10)
        self.assertEqual((e.path, e.sha256, e.mode, e.size), ("src/a.py", DIGEST_A, 0o755, 10))

    def test_defaults(self) -> None:
        e = FileEntry("a", DIGEST_A)
        self.assertEqual((e.mode, e.size), (0o644, 0))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").path = "b"  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(b"a", DIGEST_A)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry(["a"], DIGEST_A)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("", DIGEST_A)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("/etc/passwd", DIGEST_A)

    def test_dot_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a/../b", DIGEST_A)

    def test_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("./a", DIGEST_A)

    def test_empty_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a//b", DIGEST_A)

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\\b", DIGEST_A)

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\x00b", DIGEST_A)

    def test_digest_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("a", bytes(32))  # type: ignore[arg-type]

    def test_digest_wrong_length_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "a" * 63)
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "a" * 65)

    def test_digest_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "A" * 64)

    def test_digest_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "g" * 64)

    def test_empty_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "")

    def test_mode_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", DIGEST_A, mode=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("a", DIGEST_A, mode=0.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("a", DIGEST_A, mode=None)  # type: ignore[arg-type]

    def test_mode_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", DIGEST_A, mode=0).mode, 0)
        self.assertEqual(FileEntry("a", DIGEST_A, mode=0o777).mode, 0o777)
        with self.assertRaises(DigestIndexError):
            FileEntry("a", DIGEST_A, mode=-1)
        with self.assertRaises(DigestIndexError):
            FileEntry("a", DIGEST_A, mode=0o1000)

    def test_huge_mode_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", DIGEST_A, mode=10**30)

    def test_size_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", DIGEST_A, size=False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("a", DIGEST_A, size=1.0)  # type: ignore[arg-type]

    def test_size_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", DIGEST_A, size=0).size, 0)
        with self.assertRaises(DigestIndexError):
            FileEntry("a", DIGEST_A, size=-1)

    def test_huge_size_accepted_without_overflow(self) -> None:
        self.assertEqual(FileEntry("a", DIGEST_A, size=10**30).size, 10**30)


# --- DigestIndex -----------------------------------------------------------------


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.entries, ())
        self.assertEqual(idx.paths(), ())

    def test_entries_sorted_by_path(self) -> None:
        idx = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))

    def test_list_accepted_and_stored_as_tuple(self) -> None:
        idx = DigestIndex([entry("b"), entry("a")])
        self.assertIsInstance(idx.entries, tuple)

    def test_order_independent_equality(self) -> None:
        self.assertEqual(DigestIndex((entry("a"), entry("b"))), DigestIndex((entry("b"), entry("a"))))

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", DIGEST_B)))

    def test_non_entry_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((entry("a"), ("b", DIGEST_A)))  # type: ignore[arg-type]

    def test_unhashable_item_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(([1, 2],))  # type: ignore[arg-type]

    def test_entries_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex({entry("a")})  # type: ignore[arg-type]

    def test_get_present_and_absent(self) -> None:
        idx = DigestIndex((entry("a"),))
        self.assertEqual(idx.get("a"), entry("a"))
        self.assertIsNone(idx.get("missing"))

    def test_get_validates_path(self) -> None:
        idx = DigestIndex()
        with self.assertRaises(TypeError):
            idx.get(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            idx.get("../x")


# --- build_index -----------------------------------------------------------------


class TestBuildIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_sha256_size_and_mode(self) -> None:
        self.write("a.txt", b"hello", mode=0o600)
        idx = build_index(self.root)
        e = idx.get("a.txt")
        self.assertIsNotNone(e)
        assert e is not None
        self.assertEqual(e.sha256, sha(b"hello"))
        self.assertEqual(e.size, 5)
        self.assertEqual(e.mode, 0o600)

    def test_nested_paths_are_posix_relative(self) -> None:
        self.write("pkg/sub/b.txt", b"b")
        self.assertEqual(build_index(self.root).paths(), ("pkg/sub/b.txt",))

    def test_empty_file_digest(self) -> None:
        self.write("empty", b"")
        e = build_index(self.root).get("empty")
        assert e is not None
        self.assertEqual((e.sha256, e.size), (sha(b""), 0))

    def test_deterministic_across_runs(self) -> None:
        for name in ("z", "m/a", "a/b/c", "a/d"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(str(self.root)))
        self.assertEqual(build_index(self.root).paths(), ("a/b/c", "a/d", "m/a", "z"))

    def test_accepts_str_and_pathlike(self) -> None:
        self.write("f", b"1")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"q" * (3 * (1 << 16) + 7)
        self.write("big", data)
        e = build_index(self.root).get("big")
        assert e is not None
        self.assertEqual(e.sha256, sha(data))

    def test_ignore_glob_on_file_name(self) -> None:
        self.write("keep.txt")
        self.write("drop.pyc")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("keep.txt",))

    def test_ignore_glob_on_relative_path(self) -> None:
        self.write("src/a.py")
        self.write("docs/a.py")
        self.assertEqual(build_index(self.root, ignore=["docs/*"]).paths(), ("src/a.py",))

    def test_ignore_directory_prunes_contents(self) -> None:
        self.write("build/out/x.bin")
        self.write("build/y.bin")
        self.write("keep.txt")
        self.assertEqual(build_index(self.root, ignore=["build"]).paths(), ("keep.txt",))

    def test_ignore_nested_directory_name(self) -> None:
        self.write("pkg/__pycache__/m.pyc")
        self.write("pkg/m.py")
        self.assertEqual(build_index(self.root, ignore=["pkg/__pycache__"]).paths(), ("pkg/m.py",))

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md")
        self.assertEqual(build_index(self.root, ignore=["readme.md"]).paths(), ("README.md",))

    def test_ignore_none_means_no_patterns(self) -> None:
        self.write("a")
        self.assertEqual(build_index(self.root, ignore=None).paths(), ("a",))

    def test_ignore_empty_iterable_means_no_patterns(self) -> None:
        self.write("a")
        self.assertEqual(build_index(self.root, ignore=()).paths(), ("a",))

    def test_ignore_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[["*.py"]])  # type: ignore[list-item]

    def test_ignore_pattern_empty_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_pattern_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\x00"])

    def test_ignore_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.py")  # type: ignore[arg-type]

    def test_ignore_must_not_be_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=5)  # type: ignore[arg-type]

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "nope")

    def test_root_that_is_a_file_rejected(self) -> None:
        f = self.write("f")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    def test_empty_root_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("")

    def test_root_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_not_followed_or_recorded(self) -> None:
        target = self.write("real.txt", b"real")
        try:
            os.symlink(target, self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("cannot create symlinks")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_fifo_not_recorded(self) -> None:
        os.mkfifo(self.root / "pipe")
        self.write("file")
        self.assertEqual(build_index(self.root).paths(), ("file",))

    @unittest.skipUnless(hasattr(os, "chmod"), "chmod unsupported")
    def test_mode_check_detects_executable_bit(self) -> None:
        self.write("run.sh", b"#!/bin/sh\n", mode=0o755)
        self.write("data.txt", b"d", mode=0o644)
        idx = build_index(self.root)
        run = idx.get("run.sh")
        data = idx.get("data.txt")
        assert run is not None and data is not None
        self.assertEqual(stat.S_IMODE(os.stat(self.root / "run.sh").st_mode) & 0o777, 0o755)
        self.assertEqual(run.mode, 0o755)
        self.assertEqual(data.mode, 0o644)


# --- diff_indexes -----------------------------------------------------------------


class TestDiffIdentical(unittest.TestCase):
    def test_two_empty_indexes(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex())
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff())

    def test_same_index_is_identical(self) -> None:
        idx = DigestIndex((entry("a"), entry("b", DIGEST_B)))
        self.assertTrue(diff_indexes(idx, idx).identical)

    def test_identical_is_false_when_any_field_set(self) -> None:
        self.assertFalse(IndexDiff(added=("a",)).identical)
        self.assertFalse(IndexDiff(removed=("a",)).identical)
        self.assertFalse(IndexDiff(modified=("a",)).identical)
        self.assertFalse(IndexDiff(mode_changed=("a",)).identical)
        self.assertFalse(IndexDiff(renamed=(RenamePair("a", "b", DIGEST_A),)).identical)

    def test_diff_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            IndexDiff().added = ("x",)  # type: ignore[misc]


class TestDiffChanges(unittest.TestCase):
    def test_added(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex((entry("b"), entry("a", DIGEST_B))))
        self.assertEqual(diff.added, ("a", "b"))
        self.assertEqual(diff.removed, ())

    def test_removed(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex())
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.added, ())

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", DIGEST_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.renamed, ())

    def test_modified_size_only(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", size=1),)), DigestIndex((entry("a", size=2),)))
        self.assertEqual(diff.modified, ("a",))

    def test_mode_changed(self) -> None:
        diff = diff_indexes(
            DigestIndex((entry("run", mode=0o644),)),
            DigestIndex((entry("run", mode=0o755),)),
        )
        self.assertEqual(diff.mode_changed, ("run",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_mode_and_content_changed_together(self) -> None:
        diff = diff_indexes(
            DigestIndex((entry("a", DIGEST_A, 0o644),)),
            DigestIndex((entry("a", DIGEST_B, 0o600),)),
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_unchanged_paths_not_reported(self) -> None:
        idx = DigestIndex((entry("a"), entry("b", DIGEST_B)))
        after = DigestIndex((entry("a"), entry("b", DIGEST_C)))
        diff = diff_indexes(idx, after)
        self.assertEqual(diff.modified, ("b",))
        self.assertEqual(diff.added + diff.removed, ())

    def test_types_checked(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), {})  # type: ignore[arg-type]


class TestRenamePairing(unittest.TestCase):
    def test_simple_rename(self) -> None:
        diff = diff_indexes(DigestIndex((entry("old.txt", DIGEST_A),)), DigestIndex((entry("new.txt", DIGEST_A),)))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", DIGEST_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_content_change_is_not_paired(self) -> None:
        diff = diff_indexes(DigestIndex((entry("old", DIGEST_A),)), DigestIndex((entry("new", DIGEST_B),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_unpaired_add_and_remove_when_no_match(self) -> None:
        diff = diff_indexes(DigestIndex((entry("x"),)), DigestIndex((entry("y", DIGEST_B),)))
        self.assertEqual((diff.removed, diff.added), (("x",), ("y",)))

    def test_pairing_is_deterministic_for_duplicate_digests(self) -> None:
        before = DigestIndex((entry("b", DIGEST_A), entry("a", DIGEST_A)))
        after = DigestIndex((entry("y", DIGEST_A), entry("x", DIGEST_A), entry("z", DIGEST_A)))
        diff = diff_indexes(before, after)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a", "x", DIGEST_A), RenamePair("b", "y", DIGEST_A)),
        )
        self.assertEqual(diff.added, ("z",))
        self.assertEqual(diff.removed, ())

    def test_extra_removed_with_same_digest_stays_removed(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", DIGEST_A), entry("b", DIGEST_A))), DigestIndex((entry("c", DIGEST_A),)))
        self.assertEqual(diff.renamed, (RenamePair("a", "c", DIGEST_A),))
        self.assertEqual(diff.removed, ("b",))

    def test_rename_plus_modified_and_mode(self) -> None:
        before = DigestIndex((entry("keep", DIGEST_B, 0o644), entry("moved", DIGEST_A)))
        after = DigestIndex((entry("keep", DIGEST_B, 0o755), entry("renamed", DIGEST_A)))
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("moved", "renamed", DIGEST_A),))
        self.assertEqual(diff.mode_changed, ("keep",))
        self.assertEqual(diff.modified, ())

    def test_renamed_paths_not_also_in_added_or_removed(self) -> None:
        diff = diff_indexes(DigestIndex((entry("p", DIGEST_C),)), DigestIndex((entry("q", DIGEST_C),)))
        self.assertNotIn("p", diff.removed)
        self.assertNotIn("q", diff.added)

    def test_rename_pair_is_frozen(self) -> None:
        pair = RenamePair("a", "b", DIGEST_A)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pair.old_path = "c"  # type: ignore[misc]


class TestDiffFromDisk(TempTreeCase):
    def test_round_trip_detects_rename_and_mode(self) -> None:
        self.write("a/tool", b"payload", mode=0o644)
        self.write("keep", b"same", mode=0o644)
        before = build_index(self.root)
        os.rename(self.root / "a" / "tool", self.root / "a" / "tool2")
        os.chmod(self.root / "keep", 0o755)
        self.write("new", b"added")
        after = build_index(self.root)
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("a/tool", "a/tool2", sha(b"payload")),))
        self.assertEqual(diff.mode_changed, ("keep",))
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ())

    def test_ignored_changes_do_not_appear(self) -> None:
        self.write("src.py", b"1")
        before = build_index(self.root, ignore=["*.log"])
        self.write("debug.log", b"noise")
        after = build_index(self.root, ignore=["*.log"])
        self.assertTrue(diff_indexes(before, after).identical)


if __name__ == "__main__":
    unittest.main()
