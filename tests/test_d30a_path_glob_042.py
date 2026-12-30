import dataclasses
import unittest

from repo_ready.d30a_path_glob_042 import (
    MAX_LENGTH,
    MAX_SEGMENTS,
    GlobPattern,
    PathGlobError,
    TraversalError,
    match_path,
    parse_pattern,
    select_paths,
)


class MatchPathHappyTests(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("file[12].txt", "file2.txt"))
        self.assertFalse(match_path("file[12].txt", "file3.txt"))

    def test_negated_character_class(self) -> None:
        self.assertTrue(match_path("file[!12].txt", "file3.txt"))
        self.assertFalse(match_path("file[!12].txt", "file1.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "deep/er/a.py"))

    def test_trailing_double_star(self) -> None:
        self.assertTrue(match_path("docs/**", "docs/x/y.md"))
        self.assertFalse(match_path("docs/**", "src/x.md"))

    def test_double_star_alone_matches_everything(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))

    def test_star_matches_dotfiles_like_fnmatch(self) -> None:
        self.assertTrue(match_path("*", ".hidden"))


class MatchPathErrorTests(unittest.TestCase):
    def test_non_str_pattern_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            match_path(["a"], "a")  # type: ignore[arg-type]

    def test_non_str_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]

    def test_bytes_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", b"a")  # type: ignore[arg-type]

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "/etc/passwd")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("/a", "a")

    def test_parent_segment_in_path_is_traversal(self) -> None:
        with self.assertRaises(TraversalError):
            match_path("**", "a/../b")

    def test_parent_segment_in_pattern_is_traversal(self) -> None:
        with self.assertRaises(TraversalError):
            match_path("../x", "x")

    def test_traversal_is_a_path_glob_error(self) -> None:
        self.assertTrue(issubclass(TraversalError, PathGlobError))
        self.assertTrue(issubclass(PathGlobError, ValueError))

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a/./b", "a/b")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a//b", "a/b")

    def test_trailing_separator_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a/", "a/b")
        with self.assertRaises(PathGlobError):
            match_path("a", "a/")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a\\b", "a/b")

    def test_control_character_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "a\x00")
        with self.assertRaises(PathGlobError):
            match_path("a\n", "a")

    def test_del_character_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "a\x7f")

    def test_double_star_inside_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a**b", "ab")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a[bc", "ab")

    def test_negated_pattern_rejected_by_match_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("!a", "a")

    def test_bare_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("!", "a")

    def test_length_boundary(self) -> None:
        self.assertTrue(match_path("a" * MAX_LENGTH, "a" * MAX_LENGTH))
        with self.assertRaises(PathGlobError):
            match_path("a" * (MAX_LENGTH + 1), "a")
        with self.assertRaises(PathGlobError):
            match_path("a", "a" * (MAX_LENGTH + 1))

    def test_segment_count_boundary(self) -> None:
        ok = "/".join(["a"] * MAX_SEGMENTS)
        self.assertTrue(match_path(ok, ok))
        too_many = "/".join(["a"] * (MAX_SEGMENTS + 1))
        with self.assertRaises(PathGlobError):
            match_path("a", too_many)

    def test_deep_double_star_does_not_overflow(self) -> None:
        deep = "/".join(["x"] * MAX_SEGMENTS)
        pattern = "/".join(["**", "x"] * (MAX_SEGMENTS // 2))
        self.assertTrue(match_path(pattern, deep))


class ParsePatternTests(unittest.TestCase):
    def test_plain_pattern(self) -> None:
        self.assertEqual(parse_pattern("src/*.py"), GlobPattern("src/*.py", False))

    def test_negated_pattern(self) -> None:
        self.assertEqual(parse_pattern("!src/gen/*"), GlobPattern("src/gen/*", True))

    def test_bare_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_pattern("!")

    def test_empty_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_pattern("")

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_pattern(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_pattern(b"a")  # type: ignore[arg-type]

    def test_glob_pattern_is_frozen(self) -> None:
        pattern = GlobPattern("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.text = "b"  # type: ignore[misc]

    def test_direct_construction_validates_text(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobPattern("../x")
        with self.assertRaises(TypeError):
            GlobPattern(["x"])  # type: ignore[arg-type]

    def test_direct_construction_validates_negated_type(self) -> None:
        with self.assertRaises(TypeError):
            GlobPattern("a", 1)  # type: ignore[arg-type]


class SelectPathsTests(unittest.TestCase):
    def test_empty_patterns_select_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a", "b"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_result_is_sorted_and_unique(self) -> None:
        result = select_paths(["*.py"], ["b.py", "a.py", "b.py", "A.py"])
        self.assertEqual(result, ("A.py", "a.py", "b.py"))

    def test_order_of_input_does_not_change_result(self) -> None:
        forward = select_paths(["**/*.py"], ["x/a.py", "a.py", "y/z/b.py"])
        backward = select_paths(["**/*.py"], ["y/z/b.py", "a.py", "x/a.py"])
        self.assertEqual(forward, backward)
        self.assertEqual(forward, ("a.py", "x/a.py", "y/z/b.py"))

    def test_negation_excludes_earlier_match(self) -> None:
        result = select_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_positive_reincludes(self) -> None:
        result = select_paths(
            ["**/*.py", "!gen/**", "gen/keep.py"],
            ["gen/drop.py", "gen/keep.py"],
        )
        self.assertEqual(result, ("gen/keep.py",))

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!a"], ["a", "b"]), ())

    def test_negation_only_affects_later_rules_not_earlier(self) -> None:
        # The negation comes first, so nothing is excluded by it.
        result = select_paths(["!a", "a"], ["a"])
        self.assertEqual(result, ("a",))

    def test_non_matching_path_is_dropped(self) -> None:
        self.assertEqual(select_paths(["*.md"], ["a.py"]), ())

    def test_accepts_generator_of_paths(self) -> None:
        self.assertEqual(select_paths(["a"], (p for p in ["a", "b"])), ("a",))

    def test_patterns_must_be_a_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("a", ["a"])  # type: ignore[arg-type]

    def test_patterns_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]

    def test_paths_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], "a")  # type: ignore[arg-type]

    def test_paths_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], None)  # type: ignore[arg-type]

    def test_non_str_pattern_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a", 1], ["a"])  # type: ignore[list-item]

    def test_list_element_in_paths_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], [["a"]])  # type: ignore[list-item]

    def test_none_element_in_paths_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], ["a", None])  # type: ignore[list-item]

    def test_malformed_pattern_element_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["a", "../b"], ["a"])

    def test_bare_negation_element_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["!"], ["a"])

    def test_malformed_path_element_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["a"], ["a", "/abs"])

    def test_traversal_path_element_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            select_paths(["**"], ["ok", "x/../../etc"])

    def test_empty_path_element_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], [""])

    def test_bool_is_not_str(self) -> None:
        with self.assertRaises(TypeError):
            select_paths([True], ["a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
