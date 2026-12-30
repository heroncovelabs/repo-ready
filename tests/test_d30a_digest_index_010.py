import dataclasses
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_010 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    diff_indexes,
    make_index,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def entry(path: str, digest: str = H_A, size: int = 6, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, digest, size, mode)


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


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = FileEntry("a/b.txt", H_A, 6, 0o755)
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("a/b.txt", H_A, 6, 0o755))

    def test_default_mode(self) -> None:
        self.assertEqual(FileEntry("x", H_A, 0).mode, 0o644)

    def test_boundary_values_accepted(self) -> None:
        FileEntry("x", "0" * 64, 0, 0)
        FileEntry("x", "f" * 64, 10**30, 0o7777)

    def test_is_frozen(self) -> None:
        e = entry("x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            e.size = 1  # type: ignore[misc]

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(b"x", H_A, 1)  # type: ignore[arg-type]

    def test_rejects_unsafe_paths(self) -> None:
        for bad in ["", "/abs", "a//b", "a/", "./a", "a/../b", "a\\b", "a\x00b"]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                FileEntry(bad, H_A, 1)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("x", ["x"] * 64, 1)  # type: ignore[arg-type]

    def test_rejects_malformed_digest(self) -> None:
        for bad in ["", "A" * 64, "a" * 63, "a" * 65, "g" * 64, " " + "a" * 63]:
            with self.subTest(digest=bad), self.assertRaises(DigestIndexError):
                FileEntry("x", bad, 1)

    def test_rejects_bool_and_float_size(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("x", H_A, True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("x", H_A, 1.0)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, -1)

    def test_rejects_huge_size_without_overflow(self) -> None:
        # Must not be converted to float; a big int is still a valid size.
        self.assertEqual(FileEntry("x", H_A, 10**400).size, 10**400)

    def test_rejects_bad_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1, 0o10000)
        with self.assertRaises(DigestIndexError):
            FileEntry("x", H_A, 1, -1)
        with self.assertRaises(TypeError):
            FileEntry("x", H_A, 1, True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("x", H_A, 1, "644")  # type: ignore[arg-type]


class TestMakeIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(make_index(), DigestIndex(()))
        self.assertEqual(len(make_index([])), 0)

    def test_sorts_by_path(self) -> None:
        index = make_index([entry("b"), entry("a/z"), entry("a")])
        self.assertEqual([e.path for e in index.entries], ["a", "a/z", "b"])

    def test_order_independent(self) -> None:
        one = make_index([entry("a"), entry("b")])
        two = make_index([entry("b"), entry("a")])
        self.assertEqual(one, two)

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([entry("a"), entry("a", H_B)])

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_index([("a", H_A, 1)])  # type: ignore[list-item]

    def test_non_iterable_rejected(self) -> None:
        for bad in [None, 5, "abc", b"abc", {"a": 1}]:
            with self.subTest(value=bad), self.assertRaises(TypeError):
                make_index(bad)  # type: ignore[arg-type]

    def test_direct_index_validation(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex((("a", H_A, 1),))  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a")))

    def test_get(self) -> None:
        index = make_index([entry("a")])
        self.assertEqual(index.get("a"), entry("a"))
        self.assertIsNone(index.get("missing"))
        with self.assertRaises(TypeError):
            index.get(1)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            index.get("../a")


class TestBuildIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_hashes_files_recursively(self) -> None:
        self.write("pkg/a.txt", b"alpha\n", 0o644)
        self.write("b.txt", b"beta\n", 0o755)
        index = build_index(self.root)
        self.assertEqual([e.path for e in index.entries], ["b.txt", "pkg/a.txt"])
        a = index.get("pkg/a.txt")
        self.assertEqual(a.sha256, H_A)
        self.assertEqual(a.size, 6)
        self.assertEqual(a.mode, 0o644)
        self.assertEqual(index.get("b.txt").mode, 0o755)

    def test_accepts_str_root(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_index(str(self.root)).get("a.txt").sha256, H_A)

    def test_empty_file(self) -> None:
        self.write("empty", b"")
        self.assertEqual(
            build_index(self.root).get("empty").sha256,
            hashlib.sha256(b"").hexdigest(),
        )

    def test_large_file_is_chunked(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.write("big", data)
        index = build_index(self.root)
        self.assertEqual(index.get("big").sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(index.get("big").size, len(data))

    def test_ignore_by_name_glob(self) -> None:
        self.write("keep.py")
        self.write("junk.pyc")
        self.write("pkg/mod.pyc")
        index = build_index(self.root, ignore=["*.pyc"])
        self.assertEqual([e.path for e in index.entries], ["keep.py"])

    def test_ignore_directory_prunes_tree(self) -> None:
        self.write("build/out/x.bin")
        self.write("src/build.txt")
        index = build_index(self.root, ignore=["build"])
        self.assertEqual([e.path for e in index.entries], ["src/build.txt"])

    def test_ignore_full_relative_path(self) -> None:
        self.write("a/secret.txt")
        self.write("b/secret.txt")
        index = build_index(self.root, ignore=["a/secret.txt"])
        self.assertEqual([e.path for e in index.entries], ["b/secret.txt"])

    def test_ignore_accepts_any_iterable_and_duplicates(self) -> None:
        self.write("x.log")
        self.write("y.txt")
        index = build_index(self.root, ignore=("*.log", "*.log"))
        self.assertEqual([e.path for e in index.entries], ["y.txt"])
        index = build_index(self.root, ignore=iter(["*.txt"]))
        self.assertEqual([e.path for e in index.entries], ["x.log"])

    def test_ignore_none_and_empty(self) -> None:
        self.write("a.txt")
        self.assertEqual(len(build_index(self.root, ignore=None)), 1)
        self.assertEqual(len(build_index(self.root, ignore=[])), 1)

    def test_ignore_pattern_does_not_match_unrelated(self) -> None:
        self.write("notes.md")
        self.assertEqual(len(build_index(self.root, ignore=["*.txt"])), 1)

    def test_ignore_wrong_types_rejected(self) -> None:
        self.write("a.txt")
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.txt")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=5)  # type: ignore[arg-type]

    def test_ignore_empty_or_nul_pattern_rejected(self) -> None:
        self.write("a.txt")
        for bad in ["", "a\x00b"]:
            with self.subTest(pattern=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=[bad])

    def test_root_type_rejected(self) -> None:
        for bad in [None, 5, ["."], b"/tmp"]:
            with self.subTest(root=bad), self.assertRaises(TypeError):
                build_index(bad)  # type: ignore[arg-type]

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "nope")

    def test_file_root_rejected(self) -> None:
        path = self.write("a.txt")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_rejected(self) -> None:
        self.write("target.txt")
        try:
            os.symlink(self.root / "target.txt", self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlink")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_ignored_symlink_is_skipped(self) -> None:
        self.write("target.txt")
        try:
            os.symlink(self.root / "target.txt", self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlink")
        index = build_index(self.root, ignore=["link.txt"])
        self.assertEqual([e.path for e in index.entries], ["target.txt"])

    def test_mode_uses_permission_bits_only(self) -> None:
        path = self.write("x.sh")
        try:
            os.chmod(path, stat.S_IRWXU | stat.S_ISUID)
        except PermissionError:
            self.skipTest("cannot set setuid bit")
        self.assertEqual(build_index(self.root).get("x.sh").mode, 0o700)


class TestDiffIndexes(unittest.TestCase):
    def test_identical(self) -> None:
        index = make_index([entry("a"), entry("b")])
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff(unchanged=2))

    def test_empty_both(self) -> None:
        diff = diff_indexes(make_index(), make_index())
        self.assertTrue(diff.identical)
        self.assertEqual(diff.unchanged, 0)

    def test_added(self) -> None:
        diff = diff_indexes(make_index(), make_index([entry("a")]))
        self.assertEqual(diff.added, ("a",))
        self.assertFalse(diff.identical)

    def test_removed(self) -> None:
        diff = diff_indexes(make_index([entry("a")]), make_index())
        self.assertEqual(diff.removed, ("a",))
        self.assertFalse(diff.identical)

    def test_modified_content(self) -> None:
        diff = diff_indexes(make_index([entry("a")]), make_index([entry("a", H_B)]))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_modified_size_only(self) -> None:
        diff = diff_indexes(make_index([entry("a", size=6)]), make_index([entry("a", size=7)]))
        self.assertEqual(diff.modified, ("a",))

    def test_mode_change_reported(self) -> None:
        old = make_index([entry("a", mode=0o644)])
        new = make_index([entry("a", mode=0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_disabled(self) -> None:
        old = make_index([entry("a", mode=0o644)])
        new = make_index([entry("a", mode=0o755)])
        diff = diff_indexes(old, new, check_modes=False)
        self.assertTrue(diff.identical)
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.unchanged, 1)

    def test_unchanged_counts_only_fully_equal(self) -> None:
        old = make_index([entry("a", mode=0o644), entry("b")])
        new = make_index([entry("a", mode=0o600), entry("b")])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.unchanged, 1)

    def test_rename_detected(self) -> None:
        old = make_index([entry("old.txt", H_A)])
        new = make_index([entry("new.txt", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_requires_same_digest(self) -> None:
        diff = diff_indexes(make_index([entry("a", H_A)]), make_index([entry("b", H_B)]))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_rename_pairs_one_to_one_in_path_order(self) -> None:
        old = make_index([entry("a", H_A), entry("b", H_A)])
        new = make_index([entry("x", H_A), entry("y", H_A), entry("z", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a", "x", H_A), RenamePair("b", "y", H_A)),
        )
        self.assertEqual(diff.added, ("z",))
        self.assertEqual(diff.removed, ())

    def test_rename_with_extra_removed_copy(self) -> None:
        old = make_index([entry("a", H_A), entry("b", H_A)])
        new = make_index([entry("c", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "c", H_A),))
        self.assertEqual(diff.removed, ("b",))

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes(make_index([entry("a", H_A, 6)]), make_index([entry("b", H_A, 7)]))
        self.assertEqual(diff.renamed, ())

    def test_output_is_sorted_and_deterministic(self) -> None:
        old = make_index([entry("m"), entry("c", H_B), entry("q", H_C)])
        new = make_index([entry("z", H_B), entry("a"), entry("w", H_C, size=7)])
        first = diff_indexes(old, new)
        second = diff_indexes(old, new)
        self.assertEqual(first, second)
        self.assertEqual(first.added, ("w",))
        self.assertEqual(first.removed, ("q",))
        self.assertEqual(
            first.renamed,
            (RenamePair("c", "z", H_B), RenamePair("m", "a", H_A)),
        )
        self.assertEqual(first.modified, ())

    def test_wrong_types_rejected(self) -> None:
        index = make_index([entry("a")])
        with self.assertRaises(TypeError):
            diff_indexes([], index)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, index, check_modes=1)  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        diff = diff_indexes(make_index(), make_index())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]


class TestBuildAndDiffTogether(TempTreeCase):
    def test_rename_on_disk(self) -> None:
        self.write("old/name.txt", b"same\n")
        before = build_index(self.root)
        (self.root / "old" / "name.txt").rename(self.root / "new.txt")
        after = build_index(self.root)
        diff = diff_indexes(before, after)
        self.assertEqual([p.new_path for p in diff.renamed], ["new.txt"])
        self.assertEqual(diff.renamed[0].old_path, "old/name.txt")

    def test_mode_change_on_disk(self) -> None:
        path = self.write("run.sh", b"#!/bin/sh\n", 0o644)
        before = build_index(self.root)
        os.chmod(path, 0o755)
        diff = diff_indexes(before, build_index(self.root))
        self.assertEqual(diff.mode_changed, (ModeChange("run.sh", 0o644, 0o755),))


if __name__ == "__main__":
    unittest.main()
