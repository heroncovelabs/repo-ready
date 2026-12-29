"""Deterministic unit tests for repo_ready.d29a_path_glob_032."""

import unittest

from repo_ready.d29a_path_glob_032 import (
    GlobRule,
    PathGlobError,
    filter_paths,
    match_path,
    parse_rule,
    validate_path,
    validate_pattern,
)


class TestValidatePath(unittest.TestCase):
    def test_accepts_relative_path(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")

    def test_accepts_single_segment(self) -> None:
        self.assertEqual(validate_path("a"), "a")

    def test_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_rejects_trailing_slash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a//b")

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("./a")

    def test_rejects_parent_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/../b")

    def test_rejects_bare_parent(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("..")

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("..\\etc")

    def test_rejects_nul(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"a", 1, ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_path(bad)


class TestValidatePattern(unittest.TestCase):
    def test_accepts_recursive_and_wildcards(self) -> None:
        self.assertEqual(validate_pattern("src/**/*.py"), "src/**/*.py")

    def test_accepts_bracket_sets(self) -> None:
        self.assertEqual(validate_pattern("[]a]x"), "[]a]x")
        self.assertEqual(validate_pattern("[!a]x"), "[!a]x")

    def test_rejects_unclosed_bracket(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[bc")

    def test_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_rejects_absolute_and_traversal(self) -> None:
        for bad in ("/a", "a/../b", "a/./b", "a/", "a//b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_pattern(["*.py"])


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("a/b.py", "a/b.py"))
        self.assertFalse(match_path("a/b.py", "a/c.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_path("*.py", "a.py"))
        self.assertFalse(match_path("*.py", "a/b.py"))

    def test_question_mark_single_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_set_and_negated_set(self) -> None:
        self.assertTrue(match_path("[ab].txt", "a.txt"))
        self.assertFalse(match_path("[ab].txt", "c.txt"))
        self.assertTrue(match_path("[!ab].txt", "c.txt"))
        self.assertFalse(match_path("[!ab].txt", "a.txt"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_path("src/**/a.py", "lib/x/a.py"))

    def test_leading_recursive(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "x/y/a.py"))

    def test_trailing_recursive_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertFalse(match_path("src/**", "other/a"))

    def test_recursive_alone_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_inside_segment_is_plain_star(self) -> None:
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "a/xb"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_path_longer_than_pattern(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("A.py", "a.py"))

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../a", "a")
        with self.assertRaises(PathGlobError):
            match_path("a", "/a")
        with self.assertRaises(TypeError):
            match_path(None, "a")
        with self.assertRaises(TypeError):
            match_path("a", 3)


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_bare_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_empty_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_double_bang_is_invalid_pattern_text(self) -> None:
        self.assertEqual(parse_rule("!!a"), GlobRule("!a", True))

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)


class TestGlobRule(unittest.TestCase):
    def test_validates_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")

    def test_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", 0)  # type: ignore[arg-type]

    def test_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/x.md", "src/gen/g.py", "README.md"]

    def test_positive_rules_select_and_sort(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["src/**"]),
                         ("src/a.py", "src/b.py", "src/gen/g.py"))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())

    def test_negation_last_match_wins(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["src/**", "!src/gen/**"]),
                         ("src/a.py", "src/b.py"))

    def test_reinclusion_after_negation(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["**", "!src/**", "src/a.py"]),
                         ("README.md", "docs/x.md", "src/a.py"))

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(filter_paths(["a.py"], ["!a.py", "*.py"]), ("a.py",))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["!src/**"]), ())

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(filter_paths(["a", "a", "b"], ["*"]), ("a", "b"))

    def test_output_is_sorted_by_code_point(self) -> None:
        self.assertEqual(filter_paths(["b", "B", "a"], ["*"]), ("B", "a", "b"))

    def test_deterministic_across_input_order(self) -> None:
        forward = filter_paths(self.PATHS, ["**"])
        backward = filter_paths(list(reversed(self.PATHS)), ["**"])
        self.assertEqual(forward, backward)

    def test_accepts_tuples_and_rule_objects(self) -> None:
        self.assertEqual(filter_paths(tuple(self.PATHS), (GlobRule("src/**"), "!src/gen/**")),
                         ("src/a.py", "src/b.py"))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(filter_paths(["a"], ["*"]), tuple)

    def test_invalid_path_record_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a", "../b"], ["**"])

    def test_invalid_path_rejected_even_if_no_rule_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["/abs"], [])

    def test_non_str_path_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["a", ["b"]], ["**"])
        with self.assertRaises(TypeError):
            filter_paths([None], [])

    def test_invalid_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], ["a/../b"])
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], ["!"])

    def test_non_rule_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["a"], [("*",)])
        with self.assertRaises(TypeError):
            filter_paths(["a"], [None])

    def test_paths_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths("abc", ["*"])
        with self.assertRaises(TypeError):
            filter_paths(None, ["*"])
        with self.assertRaises(TypeError):
            filter_paths({"a"}, ["*"])

    def test_rules_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["a"], "*")
        with self.assertRaises(TypeError):
            filter_paths(["a"], None)


if __name__ == "__main__":
    unittest.main()
