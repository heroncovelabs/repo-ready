import unittest

from repo_ready.d28f_path_glob_012 import (
    MAX_LENGTH,
    GlobRule,
    PathGlobError,
    filter_paths,
    match_path,
    parse_rule,
    validate_path,
    validate_pattern,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*.py", "src/.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_single_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileX.txt"))
        self.assertTrue(match_path("file[!0-9].txt", "fileX.txt"))

    def test_unclosed_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("a[b", "a[b"))
        self.assertFalse(match_path("a[b", "ab"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "p/q/a.py"))
        self.assertFalse(match_path("**/a.py", "p/q/b.py"))

    def test_trailing_double_star(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertFalse(match_path("src/**", "other/a"))

    def test_only_double_star_matches_everything(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_inside_segment_acts_like_star(self) -> None:
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "a/xb"))

    def test_double_star_does_not_match_partial_segment(self) -> None:
        self.assertFalse(match_path("src/**/x", "src/ax"))

    def test_no_match_when_path_longer_than_pattern(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_no_match_when_path_shorter_than_pattern(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_dotfiles_are_not_special(self) -> None:
        self.assertTrue(match_path("*", ".hidden"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))


class TestValidatePathAndPattern(unittest.TestCase):
    def test_path_segments_returned(self) -> None:
        self.assertEqual(validate_path("a/b/c"), ("a", "b", "c"))

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_parent_traversal_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/../b")

    def test_leading_parent_traversal_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("../secret")

    def test_parent_traversal_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../*", "a")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/./b")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\0b")

    def test_overlong_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a" * (MAX_LENGTH + 1))

    def test_max_length_path_accepted(self) -> None:
        self.assertEqual(validate_path("a" * MAX_LENGTH), ("a" * MAX_LENGTH,))

    def test_path_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(["a"])
        with self.assertRaises(TypeError):
            validate_path(None)
        with self.assertRaises(TypeError):
            validate_path(b"a")

    def test_pattern_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_path(3, "a")
        with self.assertRaises(TypeError):
            match_path("a", 3.0)

    def test_pattern_with_bang_prefix_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("!a")

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("/a", "a")

    def test_bool_is_not_a_path(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(True)


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", negated=True))

    def test_bare_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!a")

    def test_empty_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_non_str_rule_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)


class TestGlobRule(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_invalid_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../a")

    def test_matches(self) -> None:
        self.assertTrue(GlobRule("*.py").matches("a.py"))
        self.assertFalse(GlobRule("*.py").matches("a.txt"))

    def test_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/gen/x.py", "README.md", "src/sub/deep/y.py"]

    def test_positive_rules_select_and_sort(self) -> None:
        self.assertEqual(
            filter_paths(["src/**/*.py"], self.PATHS),
            ["src/a.py", "src/b.py", "src/gen/x.py", "src/sub/deep/y.py"],
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/gen/**"], self.PATHS),
            ["src/a.py", "src/b.py", "src/sub/deep/y.py"],
        )

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/gen/**", "src/gen/keep.py"], ["src/gen/keep.py", "src/gen/x.py"]),
            ["src/gen/keep.py"],
        )

    def test_negation_before_positive_does_not_exclude(self) -> None:
        self.assertEqual(filter_paths(["!src/a.py", "src/*.py"], ["src/a.py"]), ["src/a.py"])

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), [])

    def test_only_negations_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(["!**"], self.PATHS), [])

    def test_no_paths_yields_empty(self) -> None:
        self.assertEqual(filter_paths(["**"], []), [])

    def test_duplicates_reported_once(self) -> None:
        self.assertEqual(filter_paths(["a"], ["a", "a"]), ["a"])

    def test_accepts_glob_rule_objects(self) -> None:
        self.assertEqual(
            filter_paths([GlobRule("**"), GlobRule("a", negated=True)], ["a", "b"]),
            ["b"],
        )

    def test_sorting_is_codepoint_order(self) -> None:
        self.assertEqual(filter_paths(["*"], ["b", "B", "a", "_"]), ["B", "_", "a", "b"])

    def test_deterministic_across_input_orders(self) -> None:
        forward = filter_paths(["**"], self.PATHS)
        backward = filter_paths(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)

    def test_invalid_path_raises_even_if_unmatched(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["src/*"], ["src/a.py", "../etc/passwd"])

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["/abs"])

    def test_non_str_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["**"], ["a", 1])

    def test_rules_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths("**", ["a"])
        with self.assertRaises(TypeError):
            filter_paths(None, ["a"])  # type: ignore[arg-type]

    def test_rule_items_must_be_rule_or_str(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths([1], ["a"])  # type: ignore[list-item]

    def test_invalid_rule_string_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["!"], ["a"])

    def test_paths_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["**"], "abc")
        with self.assertRaises(TypeError):
            filter_paths(["**"], None)  # type: ignore[arg-type]

    def test_paths_generator_accepted(self) -> None:
        self.assertEqual(filter_paths(["*"], (p for p in ["b", "a"])), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
