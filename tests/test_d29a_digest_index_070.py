import dataclasses
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_070 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    diff_indexes,
    parse_canonical,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, digest: str = H_A, mode: int = 0o644, size: int = 6) -> FileRecord:
    return FileRecord(path, digest, mode, size)


class TempTree(unittest.TestCase):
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


class TestFileRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = rec("pkg/a.txt")
        self.assertEqual((r.path, r.sha256, r.mode, r.size), ("pkg/a.txt", H_A, 0o644, 6))

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec("a").size = 1  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(b"a", H_A, 0o644, 1)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("dir/")

    def test_dot_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a/../b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("./a")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a//b")

    def test_newline_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\nb")

    def test_tab_and_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\tb")
        with self.assertRaises(DigestIndexError):
            rec("a\x00b")

    def test_surrogate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("bad\udcffname")

    def test_uppercase_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A.upper(), 0o644, 1)

    def test_short_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A[:-1], 0o644, 1)

    def test_non_str_digest_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", ["x"] * 64, 0o644, 1)  # type: ignore[arg-type]

    def test_bool_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, True, 1)  # type: ignore[arg-type]

    def test_float_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, 420.0, 1)  # type: ignore[arg-type]

    def test_mode_above_limit_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, 0o10000, 1)

    def test_negative_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, -1, 1)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, 0o644, -1)

    def test_huge_size_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, 0o644, 10**30)

    def test_size_boundaries_accepted(self) -> None:
        self.assertEqual(FileRecord("a", H_A, 0, 0).size, 0)
        self.assertEqual(FileRecord("a", H_A, 0o7777, (1 << 63) - 1).mode, 0o7777)


class TestDigestIndexConstruction(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.entries, ())
        self.assertEqual(index.paths, ())
        self.assertEqual(index.canonical_text(), "")
        self.assertEqual(index.index_digest(), hashlib.sha256(b"").hexdigest())

    def test_from_records_sorts_by_path(self) -> None:
        index = DigestIndex.from_records([rec("b"), rec("a/z"), rec("a")])
        self.assertEqual(index.paths, ("a", "a/z", "b"))

    def test_from_records_accepts_generator(self) -> None:
        index = DigestIndex.from_records(rec(p) for p in ("x", "y"))
        self.assertEqual(index.paths, ("x", "y"))

    def test_from_records_rejects_duplicates(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([rec("a"), rec("a", H_B)])

    def test_from_records_rejects_non_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([rec("a"), ["a", H_A, 0o644, 1]])  # type: ignore[list-item]

    def test_from_records_rejects_string_iterable(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records("abc")  # type: ignore[arg-type]

    def test_from_records_rejects_non_iterable(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records(5)  # type: ignore[arg-type]

    def test_from_records_rejects_list_value_without_type_error(self) -> None:
        bad = rec("a")
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([bad, [1, 2]])  # type: ignore[list-item]

    def test_direct_constructor_rejects_unsorted(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("b"), rec("a")))

    def test_direct_constructor_rejects_duplicate(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a")))

    def test_direct_constructor_rejects_list(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([rec("a")])  # type: ignore[arg-type]

    def test_direct_constructor_rejects_non_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]

    def test_get_returns_record_or_none(self) -> None:
        index = DigestIndex.from_records([rec("a")])
        self.assertEqual(index.get("a"), rec("a"))
        self.assertIsNone(index.get("missing"))

    def test_get_validates_path(self) -> None:
        index = DigestIndex()
        with self.assertRaises(DigestIndexError):
            index.get("../x")
        with self.assertRaises(DigestIndexError):
            index.get(None)  # type: ignore[arg-type]


class TestCanonicalText(unittest.TestCase):
    def test_line_format(self) -> None:
        index = DigestIndex.from_records([rec("b.txt", H_B, 0o755, 5), rec("a.txt")])
        self.assertEqual(
            index.canonical_text(),
            f"{H_A}  0644  6  a.txt\n{H_B}  0755  5  b.txt\n",
        )

    def test_path_with_spaces_round_trips(self) -> None:
        index = DigestIndex.from_records([rec("my dir/a b.txt")])
        self.assertEqual(parse_canonical(index.canonical_text()), index)

    def test_digest_matches_canonical_text(self) -> None:
        index = DigestIndex.from_records([rec("a")])
        expected = hashlib.sha256(index.canonical_text().encode()).hexdigest()
        self.assertEqual(index.index_digest(), expected)

    def test_digest_is_order_independent(self) -> None:
        one = DigestIndex.from_records([rec("a"), rec("b", H_B)])
        two = DigestIndex.from_records([rec("b", H_B), rec("a")])
        self.assertEqual(one.index_digest(), two.index_digest())

    def test_digest_changes_with_mode(self) -> None:
        one = DigestIndex.from_records([rec("a", mode=0o644)])
        two = DigestIndex.from_records([rec("a", mode=0o755)])
        self.assertNotEqual(one.index_digest(), two.index_digest())

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_canonical(""), DigestIndex())

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(b"")  # type: ignore[arg-type]

    def test_parse_rejects_missing_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(f"{H_A}  0644  6  a")

    def test_parse_rejects_malformed_line(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical("not a line\n")

    def test_parse_rejects_bad_mode_field(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(f"{H_A}  0999  6  a\n")

    def test_parse_rejects_leading_zero_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(f"{H_A}  0644  06  a\n")

    def test_parse_rejects_unsorted_text(self) -> None:
        text = f"{H_A}  0644  6  b\n{H_A}  0644  6  a\n"
        with self.assertRaises(DigestIndexError):
            parse_canonical(text)

    def test_parse_rejects_duplicate_paths(self) -> None:
        text = f"{H_A}  0644  6  a\n{H_B}  0644  5  a\n"
        with self.assertRaises(DigestIndexError):
            parse_canonical(text)


class TestBuildIndex(TempTree):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_regular_files(self) -> None:
        self.put("b.txt", b"beta\n", 0o600)
        self.put("sub/a.txt", b"alpha\n", 0o644)
        index = build_index(self.root)
        self.assertEqual(index.paths, ("b.txt", "sub/a.txt"))
        b = index.get("b.txt")
        assert b is not None
        self.assertEqual((b.sha256, b.mode, b.size), (H_B, 0o600, 5))
        a = index.get("sub/a.txt")
        assert a is not None
        self.assertEqual((a.sha256, a.size), (H_A, 6))

    def test_accepts_path_object_and_str(self) -> None:
        self.put("a.txt")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_empty_file_boundary(self) -> None:
        self.put("empty", b"")
        record = build_index(self.root).get("empty")
        assert record is not None
        self.assertEqual(record.size, 0)
        self.assertEqual(record.sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.put("big", data)
        record = build_index(self.root).get("big")
        assert record is not None
        self.assertEqual(record.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(record.size, len(data))

    def test_ignore_glob_on_file_name(self) -> None:
        self.put("keep.txt")
        self.put("skip.log")
        index = build_index(self.root, ["*.log"])
        self.assertEqual(index.paths, ("keep.txt",))

    def test_ignore_directory_prunes_contents(self) -> None:
        self.put("build/x.o")
        self.put("build/deep/y.o")
        self.put("src/a.c")
        self.assertEqual(build_index(self.root, ["build"]).paths, ("src/a.c",))

    def test_ignore_double_star(self) -> None:
        self.put("a/cache/x.pyc")
        self.put("a/b/cache/y.pyc")
        self.put("a/b/keep.py")
        self.assertEqual(build_index(self.root, ["**/cache"]).paths, ("a/b/keep.py",))

    def test_ignore_nested_path_pattern(self) -> None:
        self.put("docs/gen/out.html")
        self.put("docs/index.md")
        self.assertEqual(build_index(self.root, ["docs/gen"]).paths, ("docs/index.md",))

    def test_ignore_does_not_match_partial_segment(self) -> None:
        self.put("build_notes.txt")
        self.assertEqual(build_index(self.root, ["build"]).paths, ("build_notes.txt",))

    def test_ignore_character_class(self) -> None:
        self.put("a1.txt")
        self.put("ab.txt")
        self.assertEqual(build_index(self.root, ["a[0-9].txt"]).paths, ("ab.txt",))

    def test_ignore_accepts_tuple_and_generator(self) -> None:
        self.put("a.log")
        self.put("b.tmp")
        self.put("c.txt")
        self.assertEqual(build_index(self.root, ("*.log",)).paths, ("b.tmp", "c.txt"))
        self.assertEqual(
            build_index(self.root, (p for p in ("*.log", "*.tmp"))).paths, ("c.txt",)
        )

    def test_ignore_rejects_bare_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, "*.log")

    def test_ignore_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, [["*.log"]])  # type: ignore[list-item]

    def test_ignore_rejects_empty_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, [""])

    def test_ignore_rejects_absolute_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["/tmp"])

    def test_ignore_rejects_empty_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["a//b"])

    def test_ignore_rejects_non_iterable(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, 5)  # type: ignore[arg-type]

    def test_ignore_none_is_rejected_not_defaulted(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, None)  # type: ignore[arg-type]

    def test_root_must_be_path_like(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            build_index(b"/tmp")  # type: ignore[arg-type]

    def test_missing_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        path = self.put("file.txt")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    def test_symlink_is_rejected(self) -> None:
        self.put("real.txt")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaises(DigestIndexError) as ctx:
            build_index(self.root)
        self.assertIn("link.txt", str(ctx.exception))

    def test_symlink_root_is_rejected(self) -> None:
        target = self.root / "target"
        target.mkdir()
        link = self.root / "link"
        os.symlink(target, link)
        with self.assertRaises(DigestIndexError):
            build_index(link)

    def test_special_file_is_rejected(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_ignored_symlink_is_not_inspected(self) -> None:
        (self.root / "skip").mkdir()
        os.symlink(self.root / "nowhere", self.root / "skip" / "link")
        self.put("keep.txt")
        self.assertEqual(build_index(self.root, ["skip"]).paths, ("keep.txt",))

    def test_output_is_deterministic(self) -> None:
        for name in ("z", "m/a", "m/b", "a"):
            self.put(name)
        self.assertEqual(build_index(self.root).canonical_text(), build_index(self.root).canonical_text())
        self.assertEqual(build_index(self.root).paths, ("a", "m/a", "m/b", "z"))

    def test_mode_is_permission_bits(self) -> None:
        path = self.put("exec.sh")
        os.chmod(path, 0o755)
        record = build_index(self.root).get("exec.sh")
        assert record is not None
        self.assertEqual(record.mode, stat.S_IMODE(os.lstat(path).st_mode))
        self.assertEqual(record.mode, 0o755)

    def test_canonical_text_round_trip(self) -> None:
        self.put("a/one", b"alpha\n")
        self.put("two", b"beta\n")
        index = build_index(self.root)
        self.assertEqual(parse_canonical(index.canonical_text()), index)


class TestDiffIndexes(unittest.TestCase):
    def test_identical(self) -> None:
        index = DigestIndex.from_records([rec("a")])
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_added_and_removed(self) -> None:
        old = DigestIndex.from_records([rec("gone", H_A)])
        new = DigestIndex.from_records([rec("new", H_B)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_modified_content(self) -> None:
        old = DigestIndex.from_records([rec("a", H_A)])
        new = DigestIndex.from_records([rec("a", H_B)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added + diff.removed, ())

    def test_modified_size_only(self) -> None:
        old = DigestIndex.from_records([rec("a", H_A, size=6)])
        new = DigestIndex.from_records([rec("a", H_A, size=7)])
        self.assertEqual(diff_indexes(old, new).modified, ("a",))

    def test_mode_ignored_by_default(self) -> None:
        old = DigestIndex.from_records([rec("a", mode=0o644)])
        new = DigestIndex.from_records([rec("a", mode=0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, ())
        self.assertTrue(diff.identical)

    def test_mode_checked_when_requested(self) -> None:
        old = DigestIndex.from_records([rec("a", mode=0o644)])
        new = DigestIndex.from_records([rec("a", mode=0o755)])
        diff = diff_indexes(old, new, check_mode=True)
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_mode_and_content_both_reported(self) -> None:
        old = DigestIndex.from_records([rec("a", H_A, 0o644)])
        new = DigestIndex.from_records([rec("a", H_B, 0o600)])
        diff = diff_indexes(old, new, check_mode=True)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o600),))

    def test_rename_detected_by_digest(self) -> None:
        old = DigestIndex.from_records([rec("old/name.txt", H_A)])
        new = DigestIndex.from_records([rec("new/name.txt", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_requires_same_size(self) -> None:
        old = DigestIndex.from_records([rec("a", H_A, size=6)])
        new = DigestIndex.from_records([rec("b", H_A, size=7)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_rename_pairs_are_deterministic(self) -> None:
        old = DigestIndex.from_records([rec("x", H_A), rec("y", H_A)])
        new = DigestIndex.from_records([rec("p", H_A), rec("q", H_A), rec("r", H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("x", "p", H_A), RenamePair("y", "q", H_A)),
        )
        self.assertEqual(diff.added, ("r",))
        self.assertEqual(diff_indexes(old, new), diff)

    def test_rename_with_mode_change_still_paired(self) -> None:
        old = DigestIndex.from_records([rec("a", H_A, 0o644)])
        new = DigestIndex.from_records([rec("b", H_A, 0o755)])
        diff = diff_indexes(old, new, check_mode=True)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H_A),))
        self.assertEqual(diff.mode_changed, ())

    def test_diff_against_empty(self) -> None:
        index = DigestIndex.from_records([rec("a"), rec("b", H_B)])
        diff = diff_indexes(DigestIndex(), index)
        self.assertEqual(diff.added, ("a", "b"))
        self.assertEqual(diff_indexes(index, DigestIndex()).removed, ("a", "b"))

    def test_diff_is_sorted(self) -> None:
        old = DigestIndex.from_records([rec("m", H_B), rec("z", H_C)])
        new = DigestIndex.from_records([rec("c", H_A), rec("n", H_B)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.removed, ("z",))
        self.assertEqual(diff.renamed, (RenamePair("m", "n", H_B),))

    def test_rejects_non_index_arguments(self) -> None:
        index = DigestIndex()
        with self.assertRaises(DigestIndexError):
            diff_indexes([], index)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, {})  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(None, index)  # type: ignore[arg-type]

    def test_rejects_non_bool_check_mode(self) -> None:
        index = DigestIndex()
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, index, check_mode=1)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, index, check_mode=None)  # type: ignore[arg-type]

    def test_diff_is_frozen(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]


class TestBuildAndDiffTrees(TempTree):
    def test_end_to_end_rename_and_modify(self) -> None:
        self.put("a.txt", b"alpha\n")
        self.put("b.txt", b"beta\n")
        before = build_index(self.root)
        (self.root / "a.txt").rename(self.root / "moved.txt")
        self.put("b.txt", b"changed\n")
        after = build_index(self.root)
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("a.txt", "moved.txt", H_A),))
        self.assertEqual(diff.modified, ("b.txt",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_ignored_changes_do_not_show_in_diff(self) -> None:
        self.put("a.txt")
        before = build_index(self.root, ["*.log"])
        self.put("noise.log", b"x")
        after = build_index(self.root, ["*.log"])
        self.assertTrue(diff_indexes(before, after).identical)


if __name__ == "__main__":
    unittest.main()
