import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_030 import (
    MODE_EXECUTABLE,
    MODE_REGULAR,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    index_digest,
    parse_canonical_text,
    to_canonical_text,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def entry(path: str, digest: str = H_A, mode: int = MODE_REGULAR) -> FileEntry:
    return FileEntry(path, digest, mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"alpha\n", executable: bool = False) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, 0o755 if executable else 0o644)
        return path


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_is_stored(self) -> None:
        e = FileEntry("src/a.py", H_A, MODE_EXECUTABLE)
        self.assertEqual((e.path, e.sha256, e.mode), ("src/a.py", H_A, 0o755))

    def test_default_mode_is_regular(self) -> None:
        self.assertEqual(FileEntry("a", H_A).mode, MODE_REGULAR)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(b"a", H_A)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("", H_A)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("/etc/a", H_A)

    def test_rejects_trailing_slash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("dir/", H_A)

    def test_rejects_dot_dot_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a/../b", H_A)

    def test_rejects_dot_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a/./b", H_A)

    def test_rejects_empty_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a//b", H_A)

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\\b", H_A)

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\x00b", H_A)

    def test_rejects_newline_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\nb", H_A)

    def test_rejects_control_character_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\x7fb", H_A)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", ["x"])  # type: ignore[arg-type]

    def test_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", H_A.upper())

    def test_rejects_short_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", H_A[:-1])

    def test_rejects_non_hex_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "z" * 64)

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", H_A, True)  # type: ignore[arg-type]

    def test_rejects_float_mode(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", H_A, 420.0)  # type: ignore[arg-type]

    def test_rejects_huge_int_mode_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", H_A, 10**400)

    def test_rejects_unsupported_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", H_A, 0o600)


class TestDigestIndexConstruction(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex()
        self.assertEqual(len(idx), 0)
        self.assertEqual(idx.paths(), ())

    def test_empty_list_accepted(self) -> None:
        self.assertEqual(len(DigestIndex([])), 0)

    def test_entries_sorted_by_path(self) -> None:
        idx = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))

    def test_sort_is_codepoint_order(self) -> None:
        idx = DigestIndex((entry("b"), entry("B"), entry("_")))
        self.assertEqual(idx.paths(), ("B", "_", "b"))

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", H_B)))

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(("a",))  # type: ignore[arg-type]

    def test_non_sequence_entries_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(entry("a"))  # type: ignore[arg-type]

    def test_get_returns_entry_or_none(self) -> None:
        idx = DigestIndex((entry("a"),))
        self.assertEqual(idx.get("a"), entry("a"))
        self.assertIsNone(idx.get("missing"))

    def test_get_validates_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex().get("../x")

    def test_get_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex().get(1)  # type: ignore[arg-type]


class TestBuildIndex(TempTreeCase):
    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(len(build_index(self.root)), 0)

    def test_records_relative_posix_paths_and_digests(self) -> None:
        self.put("top.txt", b"alpha\n")
        self.put("sub/deep/b.txt", b"beta\n")
        idx = build_index(self.root)
        self.assertEqual(idx.paths(), ("sub/deep/b.txt", "top.txt"))
        self.assertEqual(idx.get("top.txt").sha256, H_A)
        self.assertEqual(idx.get("sub/deep/b.txt").sha256, H_B)

    def test_accepts_str_root(self) -> None:
        self.put("a.txt")
        self.assertEqual(build_index(str(self.root)).paths(), ("a.txt",))

    def test_executable_bit_sets_mode(self) -> None:
        self.put("run.sh", executable=True)
        self.put("plain.txt", executable=False)
        idx = build_index(self.root)
        self.assertEqual(idx.get("run.sh").mode, MODE_EXECUTABLE)
        self.assertEqual(idx.get("plain.txt").mode, MODE_REGULAR)

    def test_empty_file_hashes_to_known_digest(self) -> None:
        self.put("empty", b"")
        self.assertEqual(
            build_index(self.root).get("empty").sha256,
            hashlib.sha256(b"").hexdigest(),
        )

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 5)
        self.put("big.bin", data)
        self.assertEqual(
            build_index(self.root).get("big.bin").sha256,
            hashlib.sha256(data).hexdigest(),
        )

    def test_ignore_glob_matches_basename(self) -> None:
        self.put("keep.txt")
        self.put("drop.log")
        self.put("nested/also.log")
        idx = build_index(self.root, ignore=["*.log"])
        self.assertEqual(idx.paths(), ("keep.txt",))

    def test_ignore_glob_with_slash_matches_full_relative_path(self) -> None:
        self.put("build/out.txt")
        self.put("src/build/out.txt")
        idx = build_index(self.root, ignore=["build/*"])
        self.assertEqual(idx.paths(), ("src/build/out.txt",))

    def test_ignored_directory_is_pruned(self) -> None:
        self.put(".cache/x/y.txt")
        self.put("keep.txt")
        idx = build_index(self.root, ignore=[".cache"])
        self.assertEqual(idx.paths(), ("keep.txt",))

    def test_ignore_accepts_tuple(self) -> None:
        self.put("a.log")
        self.put("b.txt")
        self.assertEqual(build_index(self.root, ignore=("*.log",)).paths(), ("b.txt",))

    def test_ignore_none_ignores_nothing(self) -> None:
        self.put("a.log")
        self.assertEqual(build_index(self.root, ignore=None).paths(), ("a.log",))

    def test_ignore_empty_list_ignores_nothing(self) -> None:
        self.put("a.log")
        self.assertEqual(build_index(self.root, ignore=[]).paths(), ("a.log",))

    def test_ignore_is_case_sensitive(self) -> None:
        self.put("A.LOG")
        self.assertEqual(build_index(self.root, ignore=["*.log"]).paths(), ("A.LOG",))

    def test_symlinks_are_not_recorded(self) -> None:
        self.put("real.txt")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    def test_root_must_be_path_like(self) -> None:
        with self.assertRaises(TypeError):
            build_index(42)  # type: ignore[arg-type]

    def test_root_must_be_existing_directory(self) -> None:
        self.put("file.txt")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file.txt")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_ignore_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.log")  # type: ignore[arg-type]

    def test_ignore_rejects_non_str_glob(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]

    def test_ignore_rejects_empty_glob(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_rejects_nul_glob(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\x00"])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        idx = DigestIndex((entry("a"), entry("b", H_B)))
        d = diff_indexes(idx, idx)
        self.assertTrue(d.identical)
        self.assertEqual(d, IndexDiff((), (), (), (), ()))

    def test_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added(self) -> None:
        d = diff_indexes(DigestIndex(), DigestIndex((entry("new", H_C),)))
        self.assertEqual(d.added, ("new",))
        self.assertFalse(d.identical)

    def test_removed(self) -> None:
        d = diff_indexes(DigestIndex((entry("old", H_C),)), DigestIndex())
        self.assertEqual(d.removed, ("old",))
        self.assertFalse(d.identical)

    def test_modified_content(self) -> None:
        d = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", H_B),)))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual(d.renames, ())

    def test_mode_only_change(self) -> None:
        d = diff_indexes(
            DigestIndex((entry("a"),)),
            DigestIndex((entry("a", H_A, MODE_EXECUTABLE),)),
        )
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.identical)

    def test_content_and_mode_change_is_modified_only(self) -> None:
        d = diff_indexes(
            DigestIndex((entry("a"),)),
            DigestIndex((entry("a", H_B, MODE_EXECUTABLE),)),
        )
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())

    def test_rename_detected_by_digest_and_mode(self) -> None:
        d = diff_indexes(
            DigestIndex((entry("old.txt", H_B),)),
            DigestIndex((entry("new.txt", H_B),)),
        )
        self.assertEqual(d.renames, (RenamePair("old.txt", "new.txt", H_B, MODE_REGULAR),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_with_mode_change_is_not_paired(self) -> None:
        d = diff_indexes(
            DigestIndex((entry("old.sh", H_B, MODE_REGULAR),)),
            DigestIndex((entry("new.sh", H_B, MODE_EXECUTABLE),)),
        )
        self.assertEqual(d.renames, ())
        self.assertEqual(d.added, ("new.sh",))
        self.assertEqual(d.removed, ("old.sh",))

    def test_rename_pairing_is_sorted_and_one_to_one(self) -> None:
        old = DigestIndex((entry("z", H_B), entry("y", H_B)))
        new = DigestIndex((entry("b", H_B), entry("a", H_B), entry("c", H_B)))
        d = diff_indexes(old, new)
        self.assertEqual(
            d.renames,
            (
                RenamePair("y", "a", H_B, MODE_REGULAR),
                RenamePair("z", "b", H_B, MODE_REGULAR),
            ),
        )
        self.assertEqual(d.added, ("c",))
        self.assertEqual(d.removed, ())

    def test_unpaired_removal_stays_removed(self) -> None:
        d = diff_indexes(DigestIndex((entry("gone", H_C),)), DigestIndex((entry("kept", H_A),)))
        self.assertEqual(d.removed, ("gone",))
        self.assertEqual(d.added, ("kept",))
        self.assertEqual(d.renames, ())

    def test_same_path_is_never_a_rename(self) -> None:
        d = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", H_B),)))
        self.assertEqual(d.renames, ())

    def test_results_are_sorted(self) -> None:
        old = DigestIndex((entry("m", H_A), entry("n", H_B)))
        new = DigestIndex((entry("m", H_B), entry("n", H_A), entry("q", H_C), entry("p", H_C)))
        d = diff_indexes(old, new)
        self.assertEqual(d.modified, ("m", "n"))
        self.assertEqual(d.added, ("p", "q"))
        self.assertEqual(d.removed, ())
        self.assertEqual(d.renames, ())

    def test_diff_is_deterministic(self) -> None:
        old = DigestIndex((entry("a", H_A), entry("b", H_B)))
        new = DigestIndex((entry("c", H_A), entry("d", H_C)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_old_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]

    def test_new_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]


class TestCanonicalText(unittest.TestCase):
    def test_empty_index_renders_empty_text(self) -> None:
        self.assertEqual(to_canonical_text(DigestIndex()), "")

    def test_renders_sorted_lines(self) -> None:
        idx = DigestIndex((entry("b", H_B, MODE_EXECUTABLE), entry("a", H_A)))
        self.assertEqual(
            to_canonical_text(idx),
            f"644 {H_A} a\n755 {H_B} b\n",
        )

    def test_round_trip(self) -> None:
        idx = DigestIndex((entry("a b/c.txt", H_A), entry("run", H_B, MODE_EXECUTABLE)))
        self.assertEqual(parse_canonical_text(to_canonical_text(idx)), idx)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_canonical_text(""), DigestIndex())

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_canonical_text(b"644 x a\n")  # type: ignore[arg-type]

    def test_parse_rejects_missing_fields(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical_text(f"644 {H_A}\n")

    def test_parse_rejects_bad_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical_text("644 " + "G" * 64 + " a\n")

    def test_parse_rejects_unsupported_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical_text(f"600 {H_A} a\n")

    def test_parse_rejects_non_octal_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical_text(f"889 {H_A} a\n")

    def test_parse_reports_line_number(self) -> None:
        text = f"644 {H_A} a\nbogus\n"
        with self.assertRaises(DigestIndexError) as ctx:
            parse_canonical_text(text)
        self.assertIn("line 2", str(ctx.exception))

    def test_parse_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical_text(f"644 {H_A} a\n644 {H_B} a\n")

    def test_parse_rejects_unsafe_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical_text(f"644 {H_A} ../a\n")

    def test_index_digest_is_sha256_of_canonical_text(self) -> None:
        idx = DigestIndex((entry("a", H_A),))
        expected = hashlib.sha256(to_canonical_text(idx).encode("utf-8")).hexdigest()
        self.assertEqual(index_digest(idx), expected)

    def test_index_digest_empty_index(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_index_digest_independent_of_construction_order(self) -> None:
        one = DigestIndex((entry("a"), entry("b", H_B)))
        two = DigestIndex((entry("b", H_B), entry("a")))
        self.assertEqual(index_digest(one), index_digest(two))

    def test_to_canonical_text_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            to_canonical_text("644 x a")  # type: ignore[arg-type]

    def test_index_digest_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            index_digest(None)  # type: ignore[arg-type]


class TestTreeDiffEndToEnd(TempTreeCase):
    def test_build_then_diff_detects_rename_and_mode(self) -> None:
        self.put("a/one.txt", b"payload\n")
        before = build_index(self.root)
        (self.root / "a/one.txt").rename(self.root / "a/two.txt")
        os.chmod(self.root / "a/two.txt", 0o755)
        after = build_index(self.root)
        d = diff_indexes(before, after)
        self.assertEqual(d.renames, ())
        self.assertEqual(d.added, ("a/two.txt",))
        self.assertEqual(d.removed, ("a/one.txt",))

    def test_build_then_diff_identical_trees(self) -> None:
        self.put("x.txt")
        self.put("y/z.txt", b"beta\n")
        self.assertTrue(diff_indexes(build_index(self.root), build_index(self.root)).identical)


if __name__ == "__main__":
    unittest.main()
