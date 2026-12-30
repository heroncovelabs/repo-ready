import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_150 import (
    DEFAULT_ALLOWED_MODES,
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    RenamePair,
    build_digest_index,
    diff_indexes,
    find_mode_violations,
    index_digest,
    parse_canonical_text,
    to_canonical_text,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"").hexdigest()


def fd(path: str = "a.txt", sha: str = H_A, mode: int = 0o644, size: int = 6) -> FileDigest:
    return FileDigest(path, sha, mode, size)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)
        return path


class TestFileDigest(unittest.TestCase):
    def test_valid_record_is_kept(self) -> None:
        entry = fd("pkg/a.txt")
        self.assertEqual((entry.path, entry.sha256, entry.mode, entry.size), ("pkg/a.txt", H_A, 0o644, 6))

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest(b"a.txt", H_A, 0o644, 6)  # type: ignore[arg-type]

    def test_rejects_absolute_trailing_or_dot_paths(self) -> None:
        for bad in ("", "/abs", "dir/", "a//b", "./a", "a/../b", "a/.", "a\nb", "a\x00b", "a\x7f"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileDigest(bad, H_A, 0o644, 6)

    def test_rejects_non_str_sha256(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", bytes.fromhex(H_A), 0o644, 6)  # type: ignore[arg-type]

    def test_rejects_malformed_sha256(self) -> None:
        for bad in (H_A.upper(), H_A[:-1], H_A + "\n", "g" * 64, ""):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileDigest("a", bad, 0o644, 6)

    def test_rejects_non_int_mode_including_bool(self) -> None:
        for bad in ("644", 420.0, True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FileDigest("a", H_A, bad, 6)  # type: ignore[arg-type]

    def test_rejects_out_of_range_mode(self) -> None:
        for bad in (-1, 0o10000, 1 << 80):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileDigest("a", H_A, bad, 6)

    def test_rejects_bad_size(self) -> None:
        with self.assertRaises(TypeError):
            FileDigest("a", H_A, 0o644, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileDigest("a", H_A, 0o644, False)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            FileDigest("a", H_A, 0o644, -1)

    def test_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            fd().path = "b"  # type: ignore[misc]


class TestDigestIndexConstruction(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex(())
        self.assertEqual(index.entries, ())
        self.assertEqual(index.paths(), ())
        self.assertEqual(to_canonical_text(index), "")

    def test_entries_are_sorted_by_path(self) -> None:
        index = DigestIndex([fd("b"), fd("a"), fd("a/z")])
        self.assertEqual(index.paths(), ("a", "a/z", "b"))
        self.assertIsInstance(index.entries, tuple)

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((fd("a"), fd("a", sha=H_B)))

    def test_non_file_digest_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(("a.txt",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex([["a", H_A, 0o644, 6]])  # type: ignore[list-item]

    def test_entries_must_be_iterable(self) -> None:
        for bad in (None, 5, "abc", b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_get_returns_entry_or_none(self) -> None:
        index = DigestIndex((fd("a"),))
        self.assertEqual(index.get("a"), fd("a"))
        self.assertIsNone(index.get("missing"))
        with self.assertRaises(DigestIndexError):
            index.get("../a")
        with self.assertRaises(TypeError):
            index.get(None)  # type: ignore[arg-type]


class TestBuildDigestIndex(TempTree):
    def test_hashes_regular_files_with_relative_posix_paths(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.write("pkg/b.txt", b"beta\n", mode=0o755)
        index = build_digest_index(self.root)
        self.assertEqual(index.paths(), ("a.txt", "pkg/b.txt"))
        a, b = index.entries
        self.assertEqual((a.sha256, a.mode, a.size), (H_A, 0o644, 6))
        self.assertEqual((b.sha256, b.mode, b.size), (H_B, 0o755, 5))

    def test_accepts_pathlike_and_str(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.assertEqual(build_digest_index(str(self.root)), build_digest_index(self.root))

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_digest_index(self.root), DigestIndex(()))

    def test_zero_byte_file_has_empty_digest(self) -> None:
        self.write("empty", b"")
        entry = build_digest_index(self.root).entries[0]
        self.assertEqual((entry.sha256, entry.size), (H_C, 0))

    def test_ignore_globs_exclude_matching_paths(self) -> None:
        self.write("keep.py", b"alpha\n")
        self.write("skip.pyc", b"beta\n")
        self.write("build/out.bin", b"beta\n")
        index = build_digest_index(self.root, ignore=["*.pyc", "build/*"])
        self.assertEqual(index.paths(), ("keep.py",))

    def test_ignore_none_and_empty_ignore_both_keep_everything(self) -> None:
        self.write("a", b"x")
        self.assertEqual(build_digest_index(self.root, ignore=None).paths(), ("a",))
        self.assertEqual(build_digest_index(self.root, ignore=[]).paths(), ("a",))

    def test_ignore_glob_matches_full_relative_path_not_just_basename(self) -> None:
        self.write("pkg/a.txt", b"x")
        self.assertEqual(build_digest_index(self.root, ignore=["a.txt"]).paths(), ("pkg/a.txt",))
        self.assertEqual(build_digest_index(self.root, ignore=["pkg/a.txt"]).paths(), ())

    def test_ignore_match_is_case_sensitive(self) -> None:
        self.write("A.TXT", b"x")
        self.assertEqual(build_digest_index(self.root, ignore=["a.txt"]).paths(), ("A.TXT",))

    def test_symlinks_are_skipped(self) -> None:
        self.write("real.txt", b"alpha\n")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        os.symlink(self.root, self.root / "loop")
        self.assertEqual(build_digest_index(self.root).paths(), ("real.txt",))

    def test_output_is_deterministic_regardless_of_creation_order(self) -> None:
        self.write("z.txt", b"alpha\n")
        self.write("a.txt", b"beta\n")
        first = build_digest_index(self.root)
        other = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, other, True)
        (other / "a.txt").write_bytes(b"beta\n")
        (other / "z.txt").write_bytes(b"alpha\n")
        os.chmod(other / "a.txt", 0o644)
        os.chmod(other / "z.txt", 0o644)
        self.assertEqual(first, build_digest_index(other))
        self.assertEqual(index_digest(first), index_digest(build_digest_index(other)))

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root / "nope")

    def test_file_root_rejected(self) -> None:
        self.write("f", b"x")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root / "f")

    def test_root_type_errors(self) -> None:
        for bad in (None, 5, b"bytes-root", ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_digest_index(bad)  # type: ignore[arg-type]

    def test_root_with_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index("a\x00b")

    def test_ignore_type_errors(self) -> None:
        for bad in ("*.py", b"*.py", 5, [1], [None]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_digest_index(self.root, ignore=bad)  # type: ignore[arg-type]

    def test_ignore_empty_or_nul_pattern_rejected(self) -> None:
        for bad in ([""], ["a\x00"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_digest_index(self.root, ignore=bad)

    def test_unreadable_file_raises_index_error(self) -> None:
        path = self.write("secret", b"x", mode=0o000)
        if os.access(path, os.R_OK):
            self.skipTest("file remains readable (running as root)")
        with self.assertRaises(DigestIndexError):
            build_digest_index(self.root)

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * ((1 << 16) * 3 + 7)
        self.write("big", data)
        entry = build_digest_index(self.root).entries[0]
        self.assertEqual(entry.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(entry.size, len(data))


class TestCanonicalText(unittest.TestCase):
    def test_format_is_one_line_per_entry(self) -> None:
        index = DigestIndex((fd("a", H_A, 0o644, 6), fd("b", H_B, 0o755, 5)))
        self.assertEqual(
            to_canonical_text(index),
            f"{H_A}  0644  6  a\n{H_B}  0755  5  b\n",
        )

    def test_round_trip(self) -> None:
        index = DigestIndex((fd("a/b c.txt", H_A, 0o600, 6), fd("z", H_C, 0o755, 0)))
        self.assertEqual(parse_canonical_text(to_canonical_text(index)), index)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_canonical_text(""), DigestIndex(()))

    def test_parse_sorts_entries(self) -> None:
        text = f"{H_B}  0644  5  b\n{H_A}  0644  6  a\n"
        self.assertEqual(parse_canonical_text(text).paths(), ("a", "b"))

    def test_parse_rejects_malformed_lines(self) -> None:
        bad_lines = [
            f"{H_A}  0644  6  a",  # missing newline
            f"{H_A.upper()}  0644  6  a\n",
            f"{H_A}  644  6  a\n",
            f"{H_A}  0644  06  a\n",
            f"{H_A}  0644  -1  a\n",
            f"{H_A}  0644  6  \n",
            f"{H_A} 0644 6 a\n",
            f"{H_A}  0644  6  a\n\n",
            f"{H_A}  0644  6  /abs\n",
            f"{H_A}  0644  6  a/../b\n",
            f"{H_A}  0644  6  a\n{H_A}  0644  6  a\n",
        ]
        for text in bad_lines:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_canonical_text(text)

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_canonical_text(b"")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            to_canonical_text(["x"])  # type: ignore[arg-type]

    def test_index_digest_matches_canonical_text_hash(self) -> None:
        index = DigestIndex((fd("a"),))
        expected = hashlib.sha256(to_canonical_text(index).encode()).hexdigest()
        self.assertEqual(index_digest(index), expected)

    def test_index_digest_is_stable_and_content_sensitive(self) -> None:
        self.assertEqual(index_digest(DigestIndex(())), index_digest(DigestIndex(())))
        self.assertNotEqual(index_digest(DigestIndex((fd("a"),))), index_digest(DigestIndex((fd("a", H_B),))))

    def test_index_digest_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            index_digest(None)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        index = DigestIndex((fd("a"),))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).identical)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((fd("gone", H_A),))
        new = DigestIndex((fd("new", H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a", H_A),)), DigestIndex((fd("a", H_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a", mode=0o644),)), DigestIndex((fd("a", mode=0o755),)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_content_and_mode_change_reported_in_both(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a", H_A, 0o644),)), DigestIndex((fd("a", H_B, 0o600),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_is_paired_not_reported_as_add_and_remove(self) -> None:
        diff = diff_indexes(DigestIndex((fd("old.txt"),)), DigestIndex((fd("new.txt"),)))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_changed_mode_is_not_paired(self) -> None:
        diff = diff_indexes(DigestIndex((fd("old", mode=0o644),)), DigestIndex((fd("new", mode=0o755),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_rename_pairing_is_one_to_one_in_sorted_order(self) -> None:
        old = DigestIndex((fd("x1"), fd("x2")))
        new = DigestIndex((fd("y1"), fd("y2"), fd("y3")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("x1", "y1", H_A), RenamePair("x2", "y2", H_A)),
        )
        self.assertEqual(diff.added, ("y3",))
        self.assertEqual(diff.removed, ())

    def test_duplicate_content_with_no_matching_removal_is_added(self) -> None:
        diff = diff_indexes(DigestIndex((fd("keep"),)), DigestIndex((fd("keep"), fd("copy"))))
        self.assertEqual(diff.added, ("copy",))
        self.assertEqual(diff.renamed, ())

    def test_diff_tuples_are_sorted(self) -> None:
        old = DigestIndex((fd("c", H_A), fd("a", H_B), fd("b", H_C)))
        new = DigestIndex((fd("e", H_C), fd("d", H_B)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, tuple(sorted(diff.added)))
        self.assertEqual(diff.removed, tuple(sorted(diff.removed)))

    def test_diff_rejects_non_index_arguments(self) -> None:
        index = DigestIndex(())
        with self.assertRaises(TypeError):
            diff_indexes(None, index)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(index, ())  # type: ignore[arg-type]

    def test_diff_end_to_end_with_real_trees(self) -> None:
        with tempfile.TemporaryDirectory() as a_dir, tempfile.TemporaryDirectory() as b_dir:
            a, b = Path(a_dir), Path(b_dir)
            (a / "same").write_bytes(b"alpha\n")
            (a / "moved").write_bytes(b"beta\n")
            (a / "edited").write_bytes(b"alpha\n")
            (b / "same").write_bytes(b"alpha\n")
            (b / "renamed").write_bytes(b"beta\n")
            (b / "edited").write_bytes(b"beta\n")
            diff = diff_indexes(build_digest_index(a), build_digest_index(b))
            self.assertEqual(diff.renamed, (RenamePair("moved", "renamed", H_B),))
            self.assertEqual(diff.modified, ("edited",))
            self.assertEqual(diff.added, ())
            self.assertEqual(diff.removed, ())


class TestFindModeViolations(unittest.TestCase):
    def test_default_allowed_modes(self) -> None:
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))
        index = DigestIndex((fd("ok", mode=0o644), fd("exe", mode=0o755), fd("bad", mode=0o777)))
        self.assertEqual(find_mode_violations(index), ("bad",))

    def test_explicit_allowed_modes(self) -> None:
        index = DigestIndex((fd("a", mode=0o600), fd("b", mode=0o644)))
        self.assertEqual(find_mode_violations(index, [0o600]), ("b",))

    def test_empty_allowed_set_flags_everything(self) -> None:
        index = DigestIndex((fd("a"), fd("b")))
        self.assertEqual(find_mode_violations(index, []), ("a", "b"))

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(find_mode_violations(DigestIndex(())), ())

    def test_result_is_sorted(self) -> None:
        index = DigestIndex((fd("z", mode=0o777), fd("m", mode=0o777)))
        self.assertEqual(find_mode_violations(index), ("m", "z"))

    def test_rejects_bad_allowed_modes(self) -> None:
        index = DigestIndex(())
        for bad in ("644", b"x", 0o644, [True], [0o10000], [1.5]):
            with self.subTest(bad=bad), self.assertRaises((TypeError, DigestIndexError)):
                find_mode_violations(index, bad)  # type: ignore[arg-type]

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            find_mode_violations([], None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
