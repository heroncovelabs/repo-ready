import dataclasses
import unittest

from repo_ready.d29a_path_glob_132 import (
    GlobError,
    GlobPattern,
    match_glob,
    select_paths,
    validate_path,
)


class TestMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_glob("src/app/export.py", "src/app/export.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_glob("src/app/export.py", "src/app/import.py"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_glob("src/*.py", "src/a.py"))
        self.assertFalse(match_glob("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_single_character(self) -> None:
        self.assertTrue(match_glob("a?c", "abc"))
        self.assertFalse(match_glob("a?c", "ac"))
        self.assertFalse(match_glob("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_glob("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_glob("file[0-9].txt", "filex.txt"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_glob("*.PY", "a.py"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/x/y/z/a.py"))
        self.assertTrue(match_glob("**/a.py", "a.py"))
        self.assertTrue(match_glob("**/a.py", "q/r/a.py"))

    def test_trailing_double_star_matches_directory_itself_and_children(self) -> None:
        self.assertTrue(match_glob("src/**", "src"))
        self.assertTrue(match_glob("src/**", "src/a/b.py"))
        self.assertFalse(match_glob("src/**", "other/a.py"))

    def test_lone_double_star_matches_everything(self) -> None:
        self.assertTrue(match_glob("**", "a/b/c.txt"))

    def test_double_star_inside_segment_acts_as_star(self) -> None:
        self.assertTrue(match_glob("a**b", "axxb"))
        self.assertFalse(match_glob("a**b", "a/xb"))

    def test_double_star_does_not_cross_dot_segment(self) -> None:
        self.assertFalse(match_glob("**/x.py", ".hidden/x.py"))

    def test_wildcard_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_glob("*", ".env"))
        self.assertFalse(match_glob("*.py", ".a.py"))
        self.assertFalse(match_glob("?env", ".env"))

    def test_literal_leading_dot_matches(self) -> None:
        self.assertTrue(match_glob(".*", ".env"))
        self.assertTrue(match_glob(".env", ".env"))

    def test_leading_dot_inside_name_is_not_special(self) -> None:
        self.assertTrue(match_glob("a*.py", "a.b.py"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(match_glob("a/b/c", "a/b"))
        self.assertFalse(match_glob("a/b", "a/b/c"))

    def test_glob_pattern_matches_method(self) -> None:
        self.assertTrue(GlobPattern("docs/**/*.md").matches("docs/x/readme.md"))

    def test_negated_pattern_body_matches_without_inversion(self) -> None:
        self.assertTrue(match_glob("!src/*.py", "src/a.py"))
        self.assertFalse(match_glob("!src/*.py", "docs/a.md"))


class TestGlobPatternDataclass(unittest.TestCase):
    def test_is_frozen_dataclass(self) -> None:
        pattern = GlobPattern("src/**")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.text = "other"  # type: ignore[misc]

    def test_equal_patterns_compare_equal(self) -> None:
        self.assertEqual(GlobPattern("a/*"), GlobPattern("a/*"))
        self.assertNotEqual(GlobPattern("a/*"), GlobPattern("!a/*"))

    def test_negated_and_body_and_segments(self) -> None:
        pattern = GlobPattern("!src/**/*.py")
        self.assertTrue(pattern.negated)
        self.assertEqual(pattern.body, "src/**/*.py")
        self.assertEqual(pattern.segments, ("src", "**", "*.py"))

    def test_positive_pattern_not_negated(self) -> None:
        self.assertFalse(GlobPattern("src/a").negated)


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/x.md", "src/pkg/c.py", ".env"]

    def test_union_of_positive_patterns(self) -> None:
        self.assertEqual(
            select_paths(["src/*.py", "docs/*"], self.PATHS),
            ("docs/x.md", "src/a.py", "src/b.py"),
        )

    def test_result_is_sorted_by_code_point(self) -> None:
        self.assertEqual(select_paths(["**"], ["b", "B", "a", "_"]), ("B", "_", "a", "b"))

    def test_duplicate_paths_are_removed(self) -> None:
        self.assertEqual(select_paths(["src/*", "src/a.py"], ["src/a.py", "src/a.py"]), ("src/a.py",))

    def test_unmatched_paths_are_not_selected(self) -> None:
        self.assertEqual(select_paths(["docs/**"], ["src/a.py"]), ())

    def test_later_negation_removes_earlier_match(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "!src/pkg/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_later_positive_reselects_after_negation(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py", "!src/**", "src/a.py"], self.PATHS),
            ("src/a.py",),
        )

    def test_negation_order_matters(self) -> None:
        self.assertEqual(select_paths(["!src/**", "src/**"], ["src/a.py"]), ("src/a.py",))
        self.assertEqual(select_paths(["src/**", "!src/**"], ["src/a.py"]), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_empty_patterns_select_nothing(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_tuple_inputs_and_generators_accepted(self) -> None:
        self.assertEqual(select_paths(("src/*",), ("src/a", "x")), ("src/a",))
        self.assertEqual(select_paths(iter(["src/*"]), iter(["src/a"])), ("src/a",))

    def test_order_of_input_paths_does_not_change_result(self) -> None:
        forward = select_paths(["**"], ["a/1", "b/2", "a/3"])
        backward = select_paths(["**"], ["a/3", "b/2", "a/1"])
        self.assertEqual(forward, backward)

    def test_dot_files_are_not_selected_by_star(self) -> None:
        self.assertEqual(select_paths(["*"], self.PATHS), ())


class TestTraversalRejection(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("src/../etc/passwd")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("src/../*")

    def test_dot_segment_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("./src/a.py")

    def test_dot_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("src/./*")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("/etc/passwd")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("/src/*")

    def test_negated_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("!/src/*")

    def test_select_rejects_traversal_path_even_if_unmatched(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["docs/**"], ["docs/a", "../secret"])

    def test_select_rejects_traversal_pattern_even_if_no_paths(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["../*"], [])

    def test_dotdot_inside_name_is_fine(self) -> None:
        self.assertEqual(validate_path("a..b/c"), ("a..b", "c"))


class TestInvalidInput(unittest.TestCase):
    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("")

    def test_bang_only_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("!")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("src/")
        with self.assertRaises(GlobError):
            GlobPattern("src/")

    def test_double_slash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("src//a.py")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("src\\a.py")
        with self.assertRaises(GlobError):
            GlobPattern("src\\*")

    def test_control_character_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("src/a\n.py")
        with self.assertRaises(GlobError):
            GlobPattern("src/\x00*")
        with self.assertRaises(GlobError):
            validate_path("a" + chr(127))

    def test_unencodable_text_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("bad" + chr(0xD800))

    def test_non_string_path_rejected_with_type_error(self) -> None:
        for bad in (None, 3, b"a.py", ["a.py"], True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    validate_path(bad)  # type: ignore[arg-type]

    def test_non_string_pattern_rejected_with_type_error(self) -> None:
        for bad in (None, 0, ["a"], False):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    GlobPattern(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    match_glob(bad, "a")  # type: ignore[arg-type]

    def test_match_glob_validates_path_type(self) -> None:
        with self.assertRaises(TypeError):
            match_glob("a", None)  # type: ignore[arg-type]

    def test_select_rejects_bare_string_patterns(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("src/*", ["src/a"])  # type: ignore[arg-type]

    def test_select_rejects_bare_string_paths(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["src/*"], "src/a")  # type: ignore[arg-type]

    def test_select_rejects_non_string_pattern_entry(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["src/*", ["x"]], ["src/a"])  # type: ignore[list-item]

    def test_select_rejects_non_string_path_entry_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            select_paths([], ["src/a", None])  # type: ignore[list-item]

    def test_select_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["a"], 5)  # type: ignore[arg-type]

    def test_select_rejects_malformed_pattern_entry_even_if_no_paths(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["ok/*", ""], [])

    def test_select_rejects_malformed_path_entry_even_if_no_patterns(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([], ["ok", "bad//x"])

    def test_bool_is_not_a_path(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], [True])  # type: ignore[list-item]


class TestBoundaryValues(unittest.TestCase):
    def test_single_character_path(self) -> None:
        self.assertEqual(validate_path("a"), ("a",))
        self.assertTrue(match_glob("?", "a"))

    def test_very_long_path_matches_double_star(self) -> None:
        segments = ["d"] * 2000
        path = "/".join(segments) + "/x.py"
        self.assertTrue(match_glob("**/x.py", path))
        self.assertFalse(match_glob("**/y.py", path))

    def test_many_double_stars_do_not_blow_up(self) -> None:
        path = "/".join(["a"] * 300) + "/b"
        pattern = "/".join(["**"] * 20) + "/c"
        self.assertFalse(match_glob(pattern, path))
        self.assertTrue(match_glob("/".join(["**"] * 20) + "/b", path))

    def test_unicode_names_are_compared_by_code_point(self) -> None:
        self.assertEqual(select_paths(["**"], ["é.txt", "z.txt"]), ("z.txt", "é.txt"))

    def test_unclosed_bracket_is_literal(self) -> None:
        self.assertTrue(match_glob("a[", "a["))


if __name__ == "__main__":
    unittest.main()
