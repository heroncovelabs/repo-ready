import hashlib
import unittest
from collections.abc import Mapping

from repo_ready.d30b_digest_index_100 import (
    ALLOWED_MODES,
    DEFAULT_MODE,
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    parse_index,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()


def fd(path="a.txt", sha=H_A, size=5, mode=DEFAULT_MODE) -> FileDigest:
    return FileDigest(path=path, sha256=sha, size=size, mode=mode)


class TestBuildIndexHappyPath(unittest.TestCase):
    def test_hashes_content_with_sha256_and_size(self) -> None:
        index = build_index({"a.txt": b"alpha"})
        self.assertEqual(index.entries, (fd("a.txt", H_A, 5),))

    def test_entries_are_sorted_by_path_regardless_of_input_order(self) -> None:
        index = build_index({"z.txt": b"1", "a.txt": b"2", "m/b.txt": b"3"})
        self.assertEqual([e.path for e in index.entries], ["a.txt", "m/b.txt", "z.txt"])

    def test_same_input_gives_same_text_and_digest(self) -> None:
        first = build_index({"x": b"1", "y": b"2"})
        second = build_index({"y": b"2", "x": b"1"})
        self.assertEqual(first.to_text(), second.to_text())
        self.assertEqual(first.digest(), second.digest())

    def test_mode_override_applies_to_listed_file_only(self) -> None:
        index = build_index({"run.sh": b"#!", "a": b"x"}, modes={"run.sh": 0o755})
        self.assertEqual(index.as_dict()["run.sh"].mode, 0o755)
        self.assertEqual(index.as_dict()["a"].mode, DEFAULT_MODE)

    def test_bytearray_content_is_accepted(self) -> None:
        index = build_index({"a.txt": bytearray(b"alpha")})
        self.assertEqual(index.entries[0].sha256, H_A)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_mapping_gives_empty_index(self) -> None:
        index = build_index({})
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_text(), "")

    def test_empty_file_content_has_size_zero(self) -> None:
        index = build_index({"empty": b""})
        self.assertEqual(index.entries[0].size, 0)
        self.assertEqual(index.entries[0].sha256, hashlib.sha256(b"").hexdigest())

    def test_all_files_ignored_gives_empty_index(self) -> None:
        index = build_index({"a.log": b"1"}, ignore=["*.log"])
        self.assertEqual(len(index), 0)

    def test_empty_ignore_and_modes_defaults(self) -> None:
        self.assertEqual(build_index({"a": b"1"}, ignore=(), modes=None), build_index({"a": b"1"}))

    def test_size_boundary_zero_allowed_negative_rejected(self) -> None:
        self.assertEqual(fd(size=0).size, 0)
        with self.assertRaises(DigestIndexError):
            fd(size=-1)

    def test_long_path_and_large_size_are_accepted(self) -> None:
        path = "/".join(["d"] * 50) + "/file"
        index = build_index({path: b"x" * 10000})
        self.assertEqual(index.entries[0].size, 10000)

    def test_mode_boundaries(self) -> None:
        self.assertEqual(fd(mode=0o644).mode, 0o644)
        self.assertEqual(fd(mode=0o755).mode, 0o755)
        with self.assertRaises(DigestIndexError):
            fd(mode=0o600)


class TestIgnoreGlobs(unittest.TestCase):
    def test_star_does_not_cross_directories(self) -> None:
        index = build_index({"a.log": b"", "d/b.log": b""}, ignore=["*.log"])
        self.assertEqual([e.path for e in index.entries], ["d/b.log"])

    def test_double_star_matches_any_depth_including_zero(self) -> None:
        files = {"build/x": b"1", "build/a/b/y": b"2", "src/z": b"3"}
        index = build_index(files, ignore=["build/**"])
        self.assertEqual([e.path for e in index.entries], ["src/z"])

    def test_leading_double_star_matches_top_level_name(self) -> None:
        files = {"cache.pyc": b"1", "pkg/cache.pyc": b"2", "pkg/keep.py": b"3"}
        index = build_index(files, ignore=["**/*.pyc"])
        self.assertEqual([e.path for e in index.entries], ["pkg/keep.py"])

    def test_question_mark_and_character_class(self) -> None:
        files = {"f1": b"", "f12": b"", "fa": b""}
        index = build_index(files, ignore=["f?", "f[a]"])
        self.assertEqual([e.path for e in index.entries], ["f12"])

    def test_ignore_accepts_any_iterable(self) -> None:
        index = build_index({"a": b"", "b": b""}, ignore=iter(["a"]))
        self.assertEqual([e.path for e in index.entries], ["b"])


class TestCanonicalText(unittest.TestCase):
    def test_line_format_is_sha_mode_size_path(self) -> None:
        index = build_index({"run.sh": b"alpha"}, modes={"run.sh": 0o755})
        self.assertEqual(index.to_text(), f"{H_A}  0755  5  run.sh\n")

    def test_path_with_spaces_round_trips(self) -> None:
        index = build_index({"my dir/a b.txt": b"alpha"})
        self.assertEqual(parse_index(index.to_text()), index)

    def test_parse_round_trip(self) -> None:
        index = build_index({"a": b"alpha", "b/c": b"beta"}, modes={"b/c": 0o755})
        self.assertEqual(parse_index(index.to_text()), index)

    def test_parse_empty_text_gives_empty_index(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_digest_is_sha256_of_canonical_text(self) -> None:
        index = build_index({"a": b"alpha"})
        expected = hashlib.sha256(index.to_text().encode("utf-8")).hexdigest()
        self.assertEqual(index.digest(), expected)

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"bytes")  # type: ignore[arg-type]

    def test_parse_rejects_missing_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  5  a")

    def test_parse_rejects_malformed_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index("not a record\n")

    def test_parse_rejects_uppercase_hex(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A.upper()}  0644  5  a\n")

    def test_parse_rejects_leading_zero_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  05  a\n")

    def test_parse_rejects_disallowed_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0600  5  a\n")

    def test_parse_rejects_unsorted_records(self) -> None:
        text = f"{H_A}  0644  5  b\n{H_A}  0644  5  a\n"
        with self.assertRaises(DigestIndexError):
            parse_index(text)

    def test_parse_rejects_duplicate_paths(self) -> None:
        text = f"{H_A}  0644  5  a\n{H_B}  0644  4  a\n"
        with self.assertRaises(DigestIndexError):
            parse_index(text)

    def test_parse_rejects_unsafe_path_in_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  5  ../escape\n")

    def test_parse_rejects_blank_line_in_middle(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  5  a\n\n{H_B}  0644  4  b\n")


class TestFileDigestValidation(unittest.TestCase):
    def test_sha256_must_be_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(sha=bytes(32))  # type: ignore[arg-type]

    def test_sha256_must_be_64_lowercase_hex(self) -> None:
        for bad in ["", "a" * 63, "A" * 64, "g" * 64, H_A + "\n"]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    fd(sha=bad)

    def test_size_must_be_int_not_bool_or_float(self) -> None:
        for bad in [True, 1.0, "1", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    fd(size=bad)  # type: ignore[arg-type]

    def test_mode_must_be_int_not_bool(self) -> None:
        for bad in [True, 420.0, "0644", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    fd(mode=bad)  # type: ignore[arg-type]

    def test_huge_integer_mode_or_size_raises_index_error_not_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(mode=10**400)
        self.assertEqual(fd(size=10**400).size, 10**400)

    def test_allowed_modes_constant(self) -> None:
        self.assertEqual(ALLOWED_MODES, frozenset({0o644, 0o755}))


class TestPathValidation(unittest.TestCase):
    def test_non_str_path_rejected(self) -> None:
        for bad in [b"a", 1, None, ("a",)]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({bad: b""})  # type: ignore[dict-item]

    def test_list_key_from_custom_mapping_rejected(self) -> None:
        class ListKeyMapping(Mapping):
            def __getitem__(self, key):
                return b""

            def __iter__(self):
                return iter([["a"]])

            def __len__(self):
                return 1

        with self.assertRaises(DigestIndexError):
            build_index(ListKeyMapping())  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"": b""})

    def test_unsafe_paths_rejected(self) -> None:
        for bad in ["/abs", "../up", "a/../b", "./x", "a//b", "a/", "back\\slash", "nul\x00", "new\nline", "tab\tx", "del\x7f"]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({bad: b""})

    def test_non_utf8_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"bad\udc80name": b""})

    def test_fullmatch_style_path_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a\n": b""})


class TestBuildIndexValidation(unittest.TestCase):
    def test_files_must_be_mapping(self) -> None:
        for bad in [[("a", b"")], "a", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index(bad)  # type: ignore[arg-type]

    def test_content_must_be_bytes(self) -> None:
        for bad in ["text", 5, None, ["x"], [b"x"]]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({"a": bad})  # type: ignore[dict-item]

    def test_ignored_record_with_bad_content_still_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a.log": "text"}, ignore=["*.log"])  # type: ignore[dict-item]

    def test_ignored_record_with_bad_path_still_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"../x.log": b""}, ignore=["*.log"])

    def test_ignore_must_be_iterable_of_str(self) -> None:
        for bad in ["*.log", b"*.log", 5, None]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({}, ignore=bad)  # type: ignore[arg-type]

    def test_ignore_entries_must_be_valid_globs(self) -> None:
        for bad in [5, None, b"*", "", "/abs/*", "a//b", "a\\b", "x\n"]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({"a": b""}, ignore=[bad])  # type: ignore[list-item]

    def test_modes_must_be_mapping(self) -> None:
        for bad in [[("a", 0o755)], "a", 0]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({"a": b""}, modes=bad)  # type: ignore[arg-type]

    def test_empty_modes_mapping_is_not_treated_as_missing(self) -> None:
        self.assertEqual(build_index({"a": b""}, modes={}).entries[0].mode, DEFAULT_MODE)

    def test_mode_value_must_be_allowed_int(self) -> None:
        for bad in [True, 0o755 + 0.0, "0755", 0o777, None]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    build_index({"a": b""}, modes={"a": bad})  # type: ignore[dict-item]

    def test_mode_for_unknown_file_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b""}, modes={"b": 0o755})

    def test_mode_for_ignored_unknown_file_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a.log": b""}, ignore=["*.log"], modes={"zzz": 0o755})

    def test_mode_key_must_be_valid_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index({"a": b""}, modes={"../a": 0o755})


class TestDigestIndexValidation(unittest.TestCase):
    def test_entries_must_be_tuple(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=[fd()])  # type: ignore[arg-type]

    def test_entries_must_be_file_digests(self) -> None:
        for bad in [("a.txt",), (None,), ({"path": "a"},)]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    DigestIndex(entries=bad)  # type: ignore[arg-type]

    def test_entries_must_be_sorted_and_unique(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(fd("b"), fd("a")))
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(fd("a"), fd("a")))

    def test_as_dict_returns_new_mapping(self) -> None:
        index = build_index({"a": b"alpha"})
        mapping = index.as_dict()
        mapping.clear()
        self.assertEqual(len(index), 1)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_have_no_changes(self) -> None:
        index = build_index({"a": b"1", "b": b"2"})
        diff = diff_indexes(index, index)
        self.assertFalse(diff.has_changes)
        self.assertEqual(diff.unchanged, ("a", "b"))

    def test_empty_indexes_have_no_changes(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex())
        self.assertEqual(diff, IndexDiff())

    def test_added_and_removed(self) -> None:
        old = build_index({"gone": b"1"})
        new = build_index({"new": b"2"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertTrue(diff.has_changes)

    def test_modified_content(self) -> None:
        diff = diff_indexes(build_index({"a": b"1"}), build_index({"a": b"2"}))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_change_detected_without_content_change(self) -> None:
        diff = diff_indexes(build_index({"a": b"1"}), build_index({"a": b"1"}, modes={"a": 0o755}))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.unchanged, ())

    def test_rename_pairs_identical_content_and_mode(self) -> None:
        diff = diff_indexes(build_index({"old.txt": b"same"}), build_index({"new.txt": b"same"}))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt"),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_different_content_is_add_and_remove(self) -> None:
        diff = diff_indexes(build_index({"old.txt": b"one"}), build_index({"new.txt": b"two"}))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new.txt",))
        self.assertEqual(diff.removed, ("old.txt",))

    def test_rename_with_different_mode_is_not_paired(self) -> None:
        old = build_index({"old": b"x"})
        new = build_index({"new": b"x"}, modes={"new": 0o755})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_duplicate_content_pairs_one_to_one_in_path_order(self) -> None:
        old = build_index({"a": b"dup", "b": b"dup"})
        new = build_index({"x": b"dup", "y": b"dup", "z": b"dup"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "x"), RenamePair("b", "y")))
        self.assertEqual(diff.added, ("z",))
        self.assertEqual(diff.removed, ())

    def test_unpaired_removed_duplicate_stays_removed(self) -> None:
        old = build_index({"a": b"dup", "b": b"dup"})
        new = build_index({"x": b"dup"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "x"),))
        self.assertEqual(diff.removed, ("b",))

    def test_diff_output_is_sorted(self) -> None:
        old = build_index({"m": b"1", "z": b"2"})
        new = build_index({"q": b"3", "c": b"4", "b": b"5"})
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("b", "c", "q"))
        self.assertEqual(diff.removed, ("m", "z"))

    def test_diff_rejects_non_index_arguments(self) -> None:
        index = build_index({"a": b""})
        for bad in [None, {"a": index}, [index], "x"]:
            with self.subTest(bad=bad):
                with self.assertRaises(DigestIndexError):
                    diff_indexes(bad, index)  # type: ignore[arg-type]
                with self.assertRaises(DigestIndexError):
                    diff_indexes(index, bad)  # type: ignore[arg-type]

    def test_diff_is_deterministic(self) -> None:
        old = build_index({"a": b"1", "b": b"2"})
        new = build_index({"c": b"1", "b": b"3"})
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))


if __name__ == "__main__":
    unittest.main()
