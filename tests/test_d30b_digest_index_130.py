import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_130 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    build_index,
    diff_indexes,
    make_index,
    parse_index,
    render_index,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, sha: str = H_A, mode: int = 0o644, size: int = 6) -> FileRecord:
    return FileRecord(path=path, sha256=sha, mode=mode, size=size)


def idx(*records: FileRecord) -> DigestIndex:
    return make_index(list(records))


class TestFileRecordValidation(unittest.TestCase):
    def test_valid_record_is_stored_unchanged(self) -> None:
        record = rec("src/a.py")
        self.assertEqual(record.path, "src/a.py")
        self.assertEqual(record.sha256, H_A)
        self.assertEqual(record.mode, 0o644)
        self.assertEqual(record.size, 6)

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec("a").path = "b"  # type: ignore[misc]

    def test_rejects_non_str_path(self) -> None:
        for bad in (None, b"a", 1, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileRecord(path=bad, sha256=H_A, mode=0o644, size=0)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_rejects_dot_and_dotdot_segments(self) -> None:
        for bad in ("../a", "a/../b", "./a", "a/.", "."):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_rejects_empty_segments(self) -> None:
        for bad in ("a//b", "a/", "a/b/"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_rejects_backslash_and_control_characters(self) -> None:
        for bad in ("a\\b", "a\nb", "a\rb", "a\tb", "a\x00b", "a\x7fb"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_rejects_non_utf8_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("bad\udcff")

    def test_accepts_unicode_path(self) -> None:
        self.assertEqual(rec("données/ü.txt").path, "données/ü.txt")

    def test_rejects_malformed_sha256(self) -> None:
        bad_values = [
            H_A.upper(),
            H_A[:-1],
            H_A + "0",
            H_A + "\n",
            "\n" + H_A,
            "g" * 64,
            "",
            None,
            b"0" * 64,
            12,
        ]
        for bad in bad_values:
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileRecord(path="a", sha256=bad, mode=0o644, size=0)  # type: ignore[arg-type]

    def test_rejects_mode_out_of_range(self) -> None:
        for bad in (-1, 0o10000, 1 << 70):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                rec("a", mode=bad)

    def test_accepts_mode_bounds(self) -> None:
        self.assertEqual(rec("a", mode=0).mode, 0)
        self.assertEqual(rec("a", mode=0o7777).mode, 0o7777)

    def test_rejects_non_int_mode(self) -> None:
        for bad in (True, 0.5, 420.0, "0644", None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                rec("a", mode=bad)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", size=-1)

    def test_rejects_non_int_size(self) -> None:
        for bad in (False, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                rec("a", size=bad)  # type: ignore[arg-type]

    def test_accepts_very_large_size(self) -> None:
        self.assertEqual(rec("a", size=1 << 80).size, 1 << 80)


class TestDigestIndexValidation(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(DigestIndex(()).records, ())
        self.assertEqual(DigestIndex(()).paths(), ())

    def test_paths_are_in_record_order(self) -> None:
        self.assertEqual(idx(rec("a"), rec("b")).paths(), ("a", "b"))

    def test_rejects_list_of_records(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([rec("a")])  # type: ignore[arg-type]

    def test_rejects_non_record_entries(self) -> None:
        for bad in (("a",), (None,), ({"path": "a"},)):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_rejects_unsorted_records(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("b"), rec("a")))

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", sha=H_B)))


class TestMakeIndex(unittest.TestCase):
    def test_sorts_records_by_path(self) -> None:
        index = make_index([rec("c"), rec("a"), rec("b")])
        self.assertEqual(index.paths(), ("a", "b", "c"))

    def test_accepts_tuple(self) -> None:
        self.assertEqual(make_index((rec("a"),)).paths(), ("a",))

    def test_empty_input_gives_empty_index(self) -> None:
        self.assertEqual(make_index([]), DigestIndex(()))

    def test_is_deterministic_for_any_input_order(self) -> None:
        records = [rec("x/1"), rec("a"), rec("m/n"), rec("B")]
        self.assertEqual(make_index(records), make_index(list(reversed(records))))

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([rec("a"), rec("a", sha=H_B)])

    def test_rejects_non_sequence_input(self) -> None:
        for bad in (None, "abc", {rec("a")}, iter([rec("a")]), {"a": rec("a")}):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                make_index(bad)  # type: ignore[arg-type]

    def test_rejects_non_record_items(self) -> None:
        for bad in (["a"], [None], [("a", H_A, 0o644, 6)]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                make_index(bad)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes, mode: int | None = None) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path

    def test_indexes_regular_files_with_digests(self) -> None:
        self.write("pkg/a.txt", b"alpha\n", 0o644)
        self.write("b.txt", b"beta\n", 0o600)
        index = build_index(self.root)
        self.assertEqual(index.paths(), ("b.txt", "pkg/a.txt"))
        first = index.records[0]
        self.assertEqual(first.sha256, H_B)
        self.assertEqual(first.mode, 0o600)
        self.assertEqual(first.size, 5)
        self.assertEqual(index.records[1].sha256, H_A)

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_empty_file_has_known_digest(self) -> None:
        self.write("empty", b"")
        record = build_index(self.root).records[0]
        self.assertEqual(record.sha256, hashlib.sha256(b"").hexdigest())
        self.assertEqual(record.size, 0)

    def test_large_file_is_hashed_across_chunks(self) -> None:
        data = b"x" * ((1 << 16) * 3 + 17)
        self.write("big.bin", data)
        record = build_index(self.root).records[0]
        self.assertEqual(record.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(record.size, len(data))

    def test_ignore_globs_exclude_matching_paths(self) -> None:
        self.write("keep.py", b"alpha\n")
        self.write("cache/x.pyc", b"beta\n")
        self.write("deep/cache/y.pyc", b"gamma\n")
        index = build_index(self.root, ignore=["*.pyc"])
        self.assertEqual(index.paths(), ("keep.py",))

    def test_ignore_pattern_on_directory_prefix(self) -> None:
        self.write("build/out.o", b"alpha\n")
        self.write("src/main.c", b"beta\n")
        self.assertEqual(build_index(self.root, ignore=("build/*",)).paths(), ("src/main.c",))

    def test_ignored_files_are_not_read(self) -> None:
        link = self.root / "dangling"
        os.symlink(self.root / "missing-target", link)
        self.write("a.txt", b"alpha\n")
        self.assertEqual(build_index(self.root, ignore=["dangling"]).paths(), ("a.txt",))

    def test_ignore_list_may_be_empty(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.assertEqual(build_index(self.root, ignore=[]).paths(), ("a.txt",))

    def test_accepts_path_like_root(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.assertEqual(build_index(str(self.root)).paths(), ("a.txt",))

    def test_same_tree_gives_equal_index(self) -> None:
        self.write("a/1", b"alpha\n")
        self.write("b/2", b"beta\n")
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_symlink_is_rejected(self) -> None:
        self.write("target.txt", b"alpha\n")
        os.symlink(self.root / "target.txt", self.root / "link.txt")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_root_must_exist_and_be_directory(self) -> None:
        self.write("file.txt", b"alpha\n")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file.txt")

    def test_rejects_wrong_root_types(self) -> None:
        for bad in (None, 1, ["."], b"."):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(bad)  # type: ignore[arg-type]

    def test_rejects_empty_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("")

    def test_rejects_invalid_ignore_argument(self) -> None:
        self.write("a.txt", b"alpha\n")
        for bad in ("*.txt", ("",), ("a\nb",), [None], (1,), {"*.txt"}):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]


class TestRenderAndParse(unittest.TestCase):
    def test_render_canonical_line_format(self) -> None:
        text = render_index(idx(rec("a/b", sha=H_A, mode=0o755, size=6)))
        self.assertEqual(text, f"{H_A}  0755  6  a/b\n")

    def test_render_empty_index_is_empty_text(self) -> None:
        self.assertEqual(render_index(DigestIndex(())), "")

    def test_round_trip(self) -> None:
        index = idx(rec("a", H_A, 0o644, 6), rec("b c/ü", H_B, 0o600, 5), rec("z", H_C, 0o7777, 0))
        self.assertEqual(parse_index(render_index(index)), index)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex(()))

    def test_parse_sorts_records(self) -> None:
        text = f"{H_B}  0644  5  b\n{H_A}  0644  6  a\n"
        self.assertEqual(parse_index(text).paths(), ("a", "b"))

    def test_parse_rejects_missing_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  6  a")

    def test_parse_rejects_malformed_lines(self) -> None:
        bad_lines = [
            f"{H_A}  0644  6",
            f"{H_A} 0644 6 a",
            f"{H_A.upper()}  0644  6  a",
            f"{H_A}  0944  6  a",
            f"{H_A}  0644  -6  a",
            f"{H_A}  0644  06  a",
            f"{H_A}  0644  6  ",
            f"{H_A}  0644  6  ../a",
            "garbage",
        ]
        for line in bad_lines:
            with self.subTest(line=line), self.assertRaises(DigestIndexError):
                parse_index(line + "\n")

    def test_parse_rejects_blank_line_in_middle(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  6  a\n\n{H_B}  0644  5  b\n")

    def test_parse_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  6  a\n{H_B}  0644  5  a\n")

    def test_parse_rejects_non_str(self) -> None:
        for bad in (None, b"", ["line"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                parse_index(bad)  # type: ignore[arg-type]

    def test_render_rejects_non_index(self) -> None:
        for bad in (None, [rec("a")], (rec("a"),), "text"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                render_index(bad)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        diff = diff_indexes(idx(rec("a")), idx(rec("a")))
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.identical)

    def test_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).identical)

    def test_added_file(self) -> None:
        diff = diff_indexes(idx(), idx(rec("new", H_C)))
        self.assertEqual(diff.added, ("new",))
        self.assertFalse(diff.identical)

    def test_removed_file(self) -> None:
        diff = diff_indexes(idx(rec("old", H_C)), idx())
        self.assertEqual(diff.removed, ("old",))

    def test_modified_content(self) -> None:
        diff = diff_indexes(idx(rec("a", H_A)), idx(rec("a", H_B)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.renamed, ())

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(idx(rec("a", mode=0o644)), idx(rec("a", mode=0o755)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())

    def test_content_and_mode_change_are_both_reported(self) -> None:
        diff = diff_indexes(idx(rec("a", H_A, 0o644)), idx(rec("a", H_B, 0o755)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_is_paired_by_digest_and_mode(self) -> None:
        diff = diff_indexes(idx(rec("old.txt", H_A)), idx(rec("new.txt", H_A)))
        self.assertEqual(diff.renamed, (("old.txt", "new.txt"),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_different_mode_is_add_and_remove(self) -> None:
        diff = diff_indexes(idx(rec("old", H_A, 0o644)), idx(rec("new", H_A, 0o755)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        before = idx(rec("a", H_A), rec("b", H_A))
        after = idx(rec("x", H_A), rec("y", H_A), rec("z", H_A))
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (("a", "x"), ("b", "y")))
        self.assertEqual(diff.added, ("z",))
        self.assertEqual(diff.removed, ())

    def test_renamed_paths_are_not_also_added_or_removed(self) -> None:
        diff = diff_indexes(idx(rec("p", H_A)), idx(rec("q", H_A)))
        self.assertNotIn("p", diff.removed)
        self.assertNotIn("q", diff.added)

    def test_ignore_excludes_paths_on_both_sides(self) -> None:
        before = idx(rec("keep", H_A), rec("x.pyc", H_B))
        after = idx(rec("keep", H_A), rec("y.pyc", H_C))
        self.assertTrue(diff_indexes(before, after, ignore=["*.pyc"]).identical)

    def test_ignore_does_not_hide_other_changes(self) -> None:
        before = idx(rec("a", H_A), rec("c.pyc", H_B))
        after = idx(rec("a", H_B), rec("d.pyc", H_B))
        diff = diff_indexes(before, after, ignore=("*.pyc",))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ())

    def test_ignore_none_means_no_patterns(self) -> None:
        self.assertEqual(diff_indexes(idx(rec("a")), idx(), ignore=None).removed, ("a",))

    def test_results_are_sorted(self) -> None:
        before = idx(rec("m", H_A), rec("a", H_B), rec("z", H_C))
        after = idx(rec("m", H_B), rec("a", H_C), rec("z", H_A, 0o600))
        diff = diff_indexes(before, after)
        self.assertEqual(diff.modified, ("a", "m", "z"))
        self.assertEqual(diff.mode_changed, ("z",))

    def test_rejects_non_index_arguments(self) -> None:
        good = idx(rec("a"))
        for bad in (None, [rec("a")], "a", {"a": rec("a")}):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_indexes(bad, good)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_indexes(good, bad)  # type: ignore[arg-type]

    def test_rejects_invalid_ignore(self) -> None:
        good = idx(rec("a"))
        for bad in ("*.py", [1], [""], ("a\n",), 0):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_indexes(good, good, ignore=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
