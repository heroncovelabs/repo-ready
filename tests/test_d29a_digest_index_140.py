import hashlib
import unittest

from repo_ready.d29a_digest_index_140 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    ModeChange,
    RenamePair,
    SourceFile,
    build_index,
    check_modes,
    diff_indexes,
    index_sha256,
    normalize_path,
    parse_index,
    render_index,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()


def rec(path, digest=H_A, size=5, mode=0o644):
    return FileRecord(path=path, digest=digest, size=size, mode=mode)


class TestNormalizePath(unittest.TestCase):
    def test_accepts_plain_relative_path(self):
        self.assertEqual(normalize_path("src/a.py"), "src/a.py")

    def test_rejects_non_str(self):
        with self.assertRaises(TypeError):
            normalize_path(b"src/a.py")
        with self.assertRaises(TypeError):
            normalize_path(None)

    def test_rejects_empty(self):
        with self.assertRaises(DigestIndexError):
            normalize_path("")

    def test_rejects_absolute(self):
        with self.assertRaises(DigestIndexError):
            normalize_path("/etc/passwd")

    def test_rejects_dot_and_parent_components(self):
        for bad in ("../x", "a/../b", "./a", "a/./b", "a//b", "a/"):
            with self.subTest(path=bad):
                with self.assertRaises(DigestIndexError):
                    normalize_path(bad)

    def test_rejects_backslash_and_control_characters(self):
        for bad in ("a\\b", "a\nb", "a\tb", "a\x7fb", "a\x00b"):
            with self.subTest(path=repr(bad)):
                with self.assertRaises(DigestIndexError):
                    normalize_path(bad)


class TestRecords(unittest.TestCase):
    def test_source_file_defaults_mode(self):
        self.assertEqual(SourceFile("a", b"x").mode, 0o644)

    def test_source_file_rejects_str_content(self):
        with self.assertRaises(TypeError):
            SourceFile("a", "text")

    def test_source_file_rejects_bad_mode_types(self):
        with self.assertRaises(TypeError):
            SourceFile("a", b"x", mode=True)
        with self.assertRaises(TypeError):
            SourceFile("a", b"x", mode=644.0)
        with self.assertRaises(TypeError):
            SourceFile("a", b"x", mode="644")

    def test_source_file_rejects_out_of_range_mode(self):
        with self.assertRaises(DigestIndexError):
            SourceFile("a", b"x", mode=-1)
        with self.assertRaises(DigestIndexError):
            SourceFile("a", b"x", mode=0o10000)

    def test_source_file_rejects_bad_path(self):
        with self.assertRaises(DigestIndexError):
            SourceFile("../a", b"x")

    def test_file_record_rejects_bad_digest(self):
        for bad in ("", "ABC", H_A.upper(), H_A[:-1], H_A[:-1] + "g"):
            with self.subTest(digest=bad):
                with self.assertRaises(DigestIndexError):
                    FileRecord("a", bad, 0)
        with self.assertRaises(TypeError):
            FileRecord("a", b"\x00" * 32, 0)

    def test_file_record_rejects_bad_size(self):
        with self.assertRaises(DigestIndexError):
            FileRecord("a", H_A, -1)
        with self.assertRaises(TypeError):
            FileRecord("a", H_A, 1.0)
        with self.assertRaises(TypeError):
            FileRecord("a", H_A, False)

    def test_file_record_accepts_huge_size_without_overflow(self):
        big = 10 ** 400
        self.assertEqual(FileRecord("a", H_A, big).size, big)


class TestBuildIndex(unittest.TestCase):
    def test_empty_input_gives_empty_index(self):
        index = build_index([])
        self.assertEqual(len(index), 0)
        self.assertEqual(index.records, ())
        self.assertEqual(render_index(index), "")

    def test_digest_and_size_are_computed(self):
        index = build_index([SourceFile("b.txt", b"beta", mode=0o600)])
        self.assertEqual(index.records, (FileRecord("b.txt", H_B, 4, 0o600),))

    def test_records_are_sorted_by_path(self):
        index = build_index(
            [SourceFile("z", b"1"), SourceFile("a/b", b"2"), SourceFile("a", b"3")]
        )
        self.assertEqual(index.paths(), ("a", "a/b", "z"))

    def test_input_order_does_not_change_result(self):
        one = build_index([SourceFile("x", b"1"), SourceFile("y", b"2")])
        two = build_index([SourceFile("y", b"2"), SourceFile("x", b"1")])
        self.assertEqual(render_index(one), render_index(two))
        self.assertEqual(index_sha256(one), index_sha256(two))

    def test_accepts_bytearray_content(self):
        index = build_index([SourceFile("a", bytearray(b"alpha"))])
        self.assertEqual(index.get("a").digest, H_A)

    def test_ignore_none_means_no_patterns(self):
        index = build_index([SourceFile("a.pyc", b"x")], ignore=None)
        self.assertEqual(index.paths(), ("a.pyc",))

    def test_ignore_glob_excludes_matches(self):
        index = build_index(
            [SourceFile("a.py", b"x"), SourceFile("a.pyc", b"y"), SourceFile("d/z.log", b"z")],
            ignore=["*.pyc", "*.log"],
        )
        self.assertEqual(index.paths(), ("a.py",))

    def test_ignore_empty_list_excludes_nothing(self):
        index = build_index([SourceFile("a", b"x")], ignore=[])
        self.assertEqual(index.paths(), ("a",))

    def test_ignored_invalid_record_still_rejected(self):
        with self.assertRaises(TypeError):
            build_index(["not a SourceFile"], ignore=["*"])

    def test_duplicate_path_rejected_even_if_ignored(self):
        with self.assertRaises(DigestIndexError):
            build_index([SourceFile("a", b"1"), SourceFile("a", b"2")], ignore=["a"])

    def test_wrong_files_type_rejected(self):
        with self.assertRaises(TypeError):
            build_index("abc")
        with self.assertRaises(TypeError):
            build_index(None)
        with self.assertRaises(TypeError):
            build_index([("a", b"x")])

    def test_ignore_wrong_types_rejected(self):
        with self.assertRaises(TypeError):
            build_index([], ignore="*.py")
        with self.assertRaises(TypeError):
            build_index([], ignore=[["*.py"]])
        with self.assertRaises(TypeError):
            build_index([], ignore=[1])
        with self.assertRaises(DigestIndexError):
            build_index([], ignore=[""])
        with self.assertRaises(DigestIndexError):
            build_index([], ignore=["a\\b"])


class TestDigestIndex(unittest.TestCase):
    def test_sorts_and_stores_tuple(self):
        index = DigestIndex((rec("b"), rec("a")))
        self.assertEqual(index.paths(), ("a", "b"))
        self.assertIsInstance(index.records, tuple)

    def test_rejects_list_records(self):
        with self.assertRaises(TypeError):
            DigestIndex([rec("a")])

    def test_rejects_non_record_items_without_set_error(self):
        with self.assertRaises(TypeError):
            DigestIndex((["nested", "list"],))
        with self.assertRaises(TypeError):
            DigestIndex(("a",))

    def test_rejects_duplicate_paths(self):
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", digest=H_B)))

    def test_get_returns_record_or_none(self):
        index = DigestIndex((rec("a"),))
        self.assertEqual(index.get("a"), rec("a"))
        self.assertIsNone(index.get("missing"))
        with self.assertRaises(DigestIndexError):
            index.get("../a")


class TestRenderAndParse(unittest.TestCase):
    def test_render_format(self):
        index = DigestIndex((rec("a b.txt", size=5, mode=0o755),))
        self.assertEqual(render_index(index), f"{H_A}  755  5  a b.txt\n")

    def test_round_trip(self):
        index = build_index(
            [SourceFile("x/y", b"alpha", mode=0o755), SourceFile("z", b"", mode=0o600)]
        )
        self.assertEqual(parse_index(render_index(index)), index)

    def test_parse_empty_text(self):
        self.assertEqual(parse_index(""), DigestIndex(()))

    def test_parse_rejects_missing_trailing_newline(self):
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  5  a")

    def test_parse_rejects_wrong_field_count(self):
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  5\n")

    def test_parse_rejects_bad_mode_and_size(self):
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  689  5  a\n")
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  -5  a\n")
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  5x  a\n")

    def test_parse_rejects_bad_digest_and_unsafe_path(self):
        with self.assertRaises(DigestIndexError):
            parse_index("nothex  644  5  a\n")
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  5  ../a\n")

    def test_parse_rejects_blank_line(self):
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  5  a\n\n")

    def test_parse_rejects_non_str(self):
        with self.assertRaises(TypeError):
            parse_index(b"bytes")

    def test_render_rejects_non_index(self):
        with self.assertRaises(TypeError):
            render_index([rec("a")])

    def test_fingerprint_is_sha256_of_canonical_text(self):
        index = build_index([SourceFile("a", b"alpha")])
        expected = hashlib.sha256(render_index(index).encode()).hexdigest()
        self.assertEqual(index_sha256(index), expected)

    def test_fingerprint_changes_with_mode(self):
        one = build_index([SourceFile("a", b"alpha", mode=0o644)])
        two = build_index([SourceFile("a", b"alpha", mode=0o755)])
        self.assertNotEqual(index_sha256(one), index_sha256(two))

    def test_fingerprint_of_empty_index(self):
        self.assertEqual(index_sha256(DigestIndex(())), hashlib.sha256(b"").hexdigest())


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_have_empty_diff(self):
        index = DigestIndex((rec("a"),))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.is_empty)

    def test_empty_versus_empty(self):
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).is_empty)

    def test_added_and_removed(self):
        old = DigestIndex((rec("gone"),))
        new = DigestIndex((rec("new", digest=H_C),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())

    def test_modified_content(self):
        old = DigestIndex((rec("a", digest=H_A),))
        new = DigestIndex((rec("a", digest=H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_change_only(self):
        old = DigestIndex((rec("run.sh", mode=0o644),))
        new = DigestIndex((rec("run.sh", mode=0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("run.sh", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_empty)

    def test_rename_pairs_same_digest_and_mode(self):
        old = DigestIndex((rec("old/name.py"),))
        new = DigestIndex((rec("new/name.py"),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.py", "new/name.py", H_A, 0o644),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_different_mode_is_not_paired(self):
        old = DigestIndex((rec("a", mode=0o644),))
        new = DigestIndex((rec("b", mode=0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_duplicate_contents_pair_in_path_order(self):
        old = DigestIndex((rec("o2"), rec("o1")))
        new = DigestIndex((rec("n2"), rec("n1")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("o1", "n1", H_A, 0o644), RenamePair("o2", "n2", H_A, 0o644)),
        )

    def test_surplus_duplicate_stays_added_or_removed(self):
        old = DigestIndex((rec("o1"),))
        new = DigestIndex((rec("n1"), rec("n2")))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.renamed), 1)
        self.assertEqual(diff.added, ("n2",))
        self.assertEqual(diff.removed, ())

    def test_rename_and_modify_combined(self):
        old = DigestIndex((rec("a"), rec("keep", digest=H_B)))
        new = DigestIndex((rec("b"), rec("keep", digest=H_C)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H_A, 0o644),))
        self.assertEqual(diff.modified, ("keep",))

    def test_rejects_wrong_types(self):
        with self.assertRaises(TypeError):
            diff_indexes(None, DigestIndex(()))
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(()), [rec("a")])


class TestCheckModes(unittest.TestCase):
    def test_no_expectations_no_violations(self):
        self.assertEqual(check_modes(DigestIndex((rec("a"),)), {}), ())

    def test_matching_mode_passes(self):
        index = DigestIndex((rec("run.sh", mode=0o755),))
        self.assertEqual(check_modes(index, {"run.sh": 0o755}), ())

    def test_wrong_mode_reported(self):
        index = DigestIndex((rec("run.sh", mode=0o644),))
        violations = check_modes(index, {"run.sh": 0o755})
        self.assertEqual(len(violations), 1)
        self.assertEqual((violations[0].path, violations[0].expected, violations[0].actual),
                         ("run.sh", 0o755, 0o644))

    def test_missing_path_reported_with_none(self):
        violations = check_modes(DigestIndex(()), {"gone": 0o644})
        self.assertEqual(len(violations), 1)
        self.assertIsNone(violations[0].actual)

    def test_violations_sorted_by_path(self):
        index = DigestIndex((rec("b", mode=0o600), rec("a", mode=0o600)))
        violations = check_modes(index, {"b": 0o644, "a": 0o644})
        self.assertEqual([v.path for v in violations], ["a", "b"])

    def test_rejects_bad_expected_values(self):
        index = DigestIndex((rec("a"),))
        with self.assertRaises(TypeError):
            check_modes(index, [("a", 0o644)])
        with self.assertRaises(TypeError):
            check_modes(index, {"a": "644"})
        with self.assertRaises(TypeError):
            check_modes(index, {"a": True})
        with self.assertRaises(DigestIndexError):
            check_modes(index, {"a": 0o10000})
        with self.assertRaises(DigestIndexError):
            check_modes(index, {"/abs": 0o644})
        with self.assertRaises(TypeError):
            check_modes(None, {"a": 0o644})


if __name__ == "__main__":
    unittest.main()
