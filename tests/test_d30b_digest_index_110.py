import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_110 import (
    ContentChange,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_digest_index,
    diff_digest_indexes,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


H_A = digest(b"alpha\n")
H_B = digest(b"beta\n")
H_C = digest(b"gamma\n")


def entry(path: str, sha: str = H_A, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, sha, mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = FileEntry("src/a.py", H_A, 0o755)
        self.assertEqual((e.path, e.sha256, e.mode), ("src/a.py", H_A, 0o755))

    def test_mode_zero_and_max_are_accepted(self) -> None:
        self.assertEqual(FileEntry("a", H_A, 0).mode, 0)
        self.assertEqual(FileEntry("a", H_A, 0o777).mode, 0o777)

    def test_path_must_be_str(self) -> None:
        for bad in (None, b"a", 1, ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry(bad, H_A, 0o644)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("", H_A, 0o644)

    def test_path_rejects_absolute_and_trailing_slash(self) -> None:
        for bad in ("/etc/passwd", "dir/", "/"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry(bad, H_A, 0o644)

    def test_path_rejects_backslash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("dir\\file", H_A, 0o644)

    def test_path_rejects_dot_and_dotdot_parts(self) -> None:
        for bad in ("a/../b", "./a", "a//b", "a/./b", ".."):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry(bad, H_A, 0o644)

    def test_path_rejects_nul(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\x00b", H_A, 0o644)

    def test_path_rejects_unencodable_surrogate(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("bad\udcff", H_A, 0o644)

    def test_sha256_must_be_str(self) -> None:
        for bad in (None, b"0" * 64, 0, ["0" * 64]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry("a", bad, 0o644)  # type: ignore[arg-type]

    def test_sha256_rejects_wrong_length_and_case(self) -> None:
        for bad in (H_A[:-1], H_A + "0", H_A.upper(), "g" * 64, ""):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry("a", bad, 0o644)

    def test_sha256_rejects_trailing_newline(self) -> None:
        # fullmatch must reject a line break that re.match with '$' would accept.
        with self.assertRaises(DigestIndexError):
            FileEntry("a", H_A + "\n", 0o644)

    def test_mode_rejects_bool(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", H_A, True)  # type: ignore[arg-type]

    def test_mode_rejects_float_and_str(self) -> None:
        for bad in (420.0, "0o644", None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry("a", H_A, bad)  # type: ignore[arg-type]

    def test_mode_rejects_negative_and_out_of_range(self) -> None:
        for bad in (-1, 0o1000, 0o4755, 10**30):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry("a", H_A, bad)

    def test_entries_are_frozen(self) -> None:
        e = entry("a")
        with self.assertRaises(AttributeError):
            e.path = "b"  # type: ignore[misc]


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index_is_valid(self) -> None:
        index = DigestIndex(())
        self.assertEqual(len(index), 0)
        self.assertIsNone(index.get("a"))

    def test_entries_must_be_tuple(self) -> None:
        for bad in ([entry("a")], None, "abc", entry("a")):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_entries_must_hold_only_file_entries(self) -> None:
        for bad in (("a",), ([entry("a")],), (None,)):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_entries_must_be_sorted(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))

    def test_entries_must_have_unique_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", H_B)))

    def test_get_finds_entry(self) -> None:
        index = DigestIndex((entry("a"), entry("b", H_B)))
        self.assertEqual(index.get("b"), entry("b", H_B))

    def test_get_validates_path(self) -> None:
        index = DigestIndex((entry("a"),))
        for bad in (None, "", "../a", "/a", 3):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                index.get(bad)  # type: ignore[arg-type]


class TestBuildDigestIndex(TempTreeCase):
    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_digest_index(self.root), DigestIndex(()))

    def test_single_file_hashed(self) -> None:
        self.write("a.txt", b"alpha\n", 0o644)
        index = build_digest_index(str(self.root))
        self.assertEqual(index.entries, (FileEntry("a.txt", H_A, 0o644),))

    def test_accepts_path_like_root(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.assertEqual(len(build_digest_index(self.root)), 1)

    def test_nested_paths_use_posix_separators_and_are_sorted(self) -> None:
        self.write("z.txt", b"gamma\n")
        self.write("dir/b.txt", b"beta\n")
        self.write("dir/sub/a.txt", b"alpha\n")
        paths = [e.path for e in build_digest_index(self.root).entries]
        self.assertEqual(paths, ["dir/b.txt", "dir/sub/a.txt", "z.txt"])

    def test_empty_subdirectories_contribute_nothing(self) -> None:
        (self.root / "empty" / "deeper").mkdir(parents=True)
        self.assertEqual(build_digest_index(self.root), DigestIndex(()))

    def test_empty_file_has_empty_digest(self) -> None:
        self.write("empty.bin", b"")
        index = build_digest_index(self.root)
        self.assertEqual(index.entries[0].sha256, digest(b""))

    def test_build_is_deterministic(self) -> None:
        self.write("x/1.txt", b"one")
        self.write("y.txt", b"two")
        self.assertEqual(build_digest_index(self.root), build_digest_index(self.root))

    def test_mode_keeps_permission_bits_only(self) -> None:
        # Set-id and sticky bits are not permission bits; they must be dropped.
        self.write("exe", b"alpha\n", 0o755)
        real_lstat = os.lstat

        def fake_lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
            info = real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]
            if os.path.basename(str(path)) != "exe":
                return info
            return os.stat_result((info.st_mode | stat.S_ISUID | stat.S_ISVTX,) + tuple(info)[1:])

        from unittest import mock

        with mock.patch("repo_ready.d30b_digest_index_110.os.lstat", fake_lstat):
            index = build_digest_index(self.root)
        self.assertEqual(index.entries[0].mode, 0o755)

    def test_ignore_matches_basename(self) -> None:
        self.write("keep.txt", b"alpha\n")
        self.write("deep/skip.log", b"beta\n")
        index = build_digest_index(self.root, ["*.log"])
        self.assertEqual([e.path for e in index.entries], ["keep.txt"])

    def test_ignore_matches_full_relative_path(self) -> None:
        self.write("build/out.txt", b"alpha\n")
        self.write("src/out.txt", b"beta\n")
        index = build_digest_index(self.root, ["build/*"])
        self.assertEqual([e.path for e in index.entries], ["src/out.txt"])

    def test_ignore_directory_skips_whole_subtree(self) -> None:
        self.write("cache/a.txt", b"alpha\n")
        self.write("cache/nested/b.txt", b"beta\n")
        self.write("c.txt", b"gamma\n")
        index = build_digest_index(self.root, ("cache",))
        self.assertEqual([e.path for e in index.entries], ["c.txt"])

    def test_ignore_none_and_empty_list_ignore_nothing(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.assertEqual(len(build_digest_index(self.root, None)), 1)
        self.assertEqual(len(build_digest_index(self.root, [])), 1)

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md", b"alpha\n")
        self.assertEqual(len(build_digest_index(self.root, ["*.MD"])), 1)

    def test_ignore_rejects_wrong_container(self) -> None:
        for bad in ("*.log", {"*.log"}, 5, b"*.log"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_digest_index(self.root, bad)  # type: ignore[arg-type]

    def test_ignore_rejects_bad_glob_items(self) -> None:
        for bad in ([""], [3], [None], ["a\x00"], [["*.log"]]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_digest_index(self.root, bad)  # type: ignore[arg-type]

    def test_root_rejects_wrong_type(self) -> None:
        for bad in (None, 3, True, ["x"], b"/tmp"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_digest_index(bad)  # type: ignore[arg-type]

    def test_root_rejects_empty_or_nul_string(self) -> None:
        for bad in ("", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_digest_index(bad)

    def test_root_must_exist_and_be_directory(self) -> None:
        self.write("file.txt", b"alpha\n")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root / "file.txt")

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_symlink_is_rejected(self) -> None:
        self.write("real.txt", b"alpha\n")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_symlinked_directory_is_rejected(self) -> None:
        other = self.root / "other"
        other.mkdir()
        os.symlink(other, self.root / "linked")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unavailable")
    def test_fifo_is_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root)

    def test_non_utf8_name_is_rejected(self) -> None:
        # Names with lone surrogates cannot be encoded as UTF-8 canonical paths.
        self.write("ok.txt", b"alpha\n")
        bad_name = "bad\udcff.txt"
        real_scandir = os.scandir

        class _Entry:
            def __init__(self, item: os.DirEntry[str]) -> None:
                self.name = bad_name
                self.path = item.path

        class _Iter:
            def __init__(self, items: list[_Entry]) -> None:
                self.items = items

            def __enter__(self) -> "_Iter":
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def __iter__(self):  # type: ignore[no-untyped-def]
                return iter(self.items)

        def fake_scandir(path: str) -> _Iter:
            if os.path.abspath(path) == os.path.abspath(self.root):
                return _Iter([_Entry(e) for e in real_scandir(path)])
            return real_scandir(path)

        from unittest import mock

        with mock.patch("repo_ready.d30b_digest_index_110.os.scandir", fake_scandir):
            with self.assertRaises(DigestIndexError):
                build_digest_index(self.root)

    def test_unicode_names_are_sorted_by_code_point(self) -> None:
        self.write("é.txt", b"alpha\n")
        self.write("z.txt", b"beta\n")
        paths = [e.path for e in build_digest_index(self.root).entries]
        self.assertEqual(paths, ["z.txt", "é.txt"])

    def test_digest_matches_content_change(self) -> None:
        path = self.write("a.txt", b"alpha\n")
        before = build_digest_index(self.root).entries[0].sha256
        path.write_bytes(b"changed\n")
        after = build_digest_index(self.root).entries[0].sha256
        self.assertNotEqual(before, after)
        self.assertEqual(after, digest(b"changed\n"))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.write("big.bin", data)
        self.assertEqual(build_digest_index(self.root).entries[0].sha256, digest(data))


class TestDiffDigestIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        index = DigestIndex((entry("a"), entry("b", H_B)))
        diff = diff_digest_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_digest_indexes(DigestIndex(()), DigestIndex(())).identical)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((entry("a"), entry("b", H_B)))
        new = DigestIndex((entry("b", H_B), entry("c", H_C)))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.added, ("c",))
        self.assertFalse(diff.identical)

    def test_content_modified(self) -> None:
        old = DigestIndex((entry("a", H_A),))
        new = DigestIndex((entry("a", H_B),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.modified, (ContentChange("a", H_A, H_B),))
        self.assertEqual(diff.renamed, ())

    def test_mode_changed_reported_when_checked(self) -> None:
        old = DigestIndex((entry("a", H_A, 0o644),))
        new = DigestIndex((entry("a", H_A, 0o755),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_check_mode_false(self) -> None:
        old = DigestIndex((entry("a", H_A, 0o644),))
        new = DigestIndex((entry("a", H_A, 0o755),))
        self.assertTrue(diff_digest_indexes(old, new, check_mode=False).identical)

    def test_content_change_still_reported_without_mode_check(self) -> None:
        old = DigestIndex((entry("a", H_A, 0o644),))
        new = DigestIndex((entry("a", H_B, 0o755),))
        diff = diff_digest_indexes(old, new, check_mode=False)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_detected_by_identical_digest(self) -> None:
        old = DigestIndex((entry("old.txt", H_A),))
        new = DigestIndex((entry("new.txt", H_A),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_requires_same_mode_when_checked(self) -> None:
        old = DigestIndex((entry("old.txt", H_A, 0o644),))
        new = DigestIndex((entry("new.txt", H_A, 0o755),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new.txt",))
        self.assertEqual(diff.removed, ("old.txt",))

    def test_rename_ignores_mode_when_unchecked(self) -> None:
        old = DigestIndex((entry("old.txt", H_A, 0o644),))
        new = DigestIndex((entry("new.txt", H_A, 0o755),))
        diff = diff_digest_indexes(old, new, check_mode=False)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex((entry("a"), entry("b")))
        new = DigestIndex((entry("x"), entry("y")))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a", "x", H_A), RenamePair("b", "y", H_A)),
        )

    def test_surplus_duplicates_stay_added_or_removed(self) -> None:
        old = DigestIndex((entry("a"), entry("b")))
        new = DigestIndex((entry("x"),))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "x", H_A),))
        self.assertEqual(diff.removed, ("b",))
        self.assertEqual(diff.added, ())

    def test_modified_file_is_not_a_rename(self) -> None:
        old = DigestIndex((entry("a", H_A),))
        new = DigestIndex((entry("a", H_B),))
        self.assertEqual(diff_digest_indexes(old, new).renamed, ())

    def test_output_tuples_are_sorted(self) -> None:
        old = DigestIndex((entry("m", H_A), entry("n", H_B)))
        new = DigestIndex((entry("p", H_C), entry("q", H_C)))
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.added, tuple(sorted(diff.added)))
        self.assertEqual(diff.removed, tuple(sorted(diff.removed)))

    def test_diff_is_deterministic(self) -> None:
        old = DigestIndex((entry("a"), entry("b", H_B)))
        new = DigestIndex((entry("c"), entry("d", H_C)))
        self.assertEqual(diff_digest_indexes(old, new), diff_digest_indexes(old, new))

    def test_diff_rejects_non_index_arguments(self) -> None:
        index = DigestIndex((entry("a"),))
        for old, new in ((None, index), (index, [entry("a")]), ("x", "y")):
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_digest_indexes(old, new)  # type: ignore[arg-type]

    def test_check_mode_must_be_bool(self) -> None:
        index = DigestIndex(())
        for bad in (None, 0, 1, "yes", []):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_digest_indexes(index, index, check_mode=bad)  # type: ignore[arg-type]

    def test_diff_end_to_end_with_real_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "keep.txt").write_bytes(b"alpha\n")
            (root / "moved.txt").write_bytes(b"beta\n")
            (root / "ignored.log").write_bytes(b"noise\n")
            before = build_digest_index(root, ["*.log"])
            (root / "moved.txt").rename(root / "renamed.txt")
            (root / "keep.txt").write_bytes(b"changed\n")
            (root / "ignored.log").write_bytes(b"more noise\n")
            after = build_digest_index(root, ["*.log"])
        diff = diff_digest_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("moved.txt", "renamed.txt", H_B),))
        self.assertEqual(diff.modified, (ContentChange("keep.txt", H_A, digest(b"changed\n")),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())


if __name__ == "__main__":
    unittest.main()
