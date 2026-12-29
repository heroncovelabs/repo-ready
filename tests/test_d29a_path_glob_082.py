"""Deterministic unit tests for repo_ready.d29a_path_glob_082."""

import dataclasses
import unittest

from repo_ready.d29a_path_glob_082 import (
    MAX_TEXT_LENGTH,
    GlobRule,
    PathGlobError,
    glob_match,
    parse_rule,
    parse_rules,
    path_glob,
    validate_path,
    validate_pattern,
)

FILES = [
    "README.md",
    "src/app.py",
    "src/pkg/__init__.py",
    "src/pkg/core/engine.py",
    "src/pkg/core/engine_test.py",
    "tests/test_app.py",
    "docs/a/b/c.md",
    ".hidden",
    "src/.cache/x.py",
]


class TestGlobMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/app.py", "src/app.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(glob_match("src/app.py", "src/apps.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/app.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(glob_match("src/*.py", "src/pkg/app.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(glob_match("tests/test_*.py", "tests/test_.py"))

    def test_question_matches_exactly_one_char(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "abbc"))

    def test_bracket_class(self) -> None:
        self.assertTrue(glob_match("file[12].txt", "file2.txt"))
        self.assertFalse(glob_match("file[12].txt", "file3.txt"))

    def test_bracket_range(self) -> None:
        self.assertTrue(glob_match("v[0-9].md", "v7.md"))
        self.assertFalse(glob_match("v[0-9].md", "va.md"))

    def test_negated_bracket_class(self) -> None:
        self.assertTrue(glob_match("x[!0-9]", "xa"))
        self.assertFalse(glob_match("x[!0-9]", "x5"))
        self.assertTrue(glob_match("x[^0-9]", "xa"))

    def test_bracket_with_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(glob_match("a[]]b", "a]b"))
        self.assertFalse(glob_match("a[]]b", "ab"))

    def test_bracket_dash_at_end_is_literal(self) -> None:
        self.assertTrue(glob_match("a[x-]", "a-"))
        self.assertTrue(glob_match("a[x-]", "ax"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(glob_match("src/pkg/core", "src"))

    def test_path_longer_than_pattern(self) -> None:
        self.assertFalse(glob_match("src", "src/app.py"))

    def test_star_backtracks(self) -> None:
        self.assertTrue(glob_match("*a*b*c", "xxaxxbxxc"))
        self.assertFalse(glob_match("*a*b*c", "xxaxxcxxb"))


class TestRecursiveStar(unittest.TestCase):
    def test_double_star_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/app.py", "src/app.py"))

    def test_double_star_one_segment(self) -> None:
        self.assertTrue(glob_match("src/**/app.py", "src/pkg/app.py"))

    def test_double_star_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/engine.py", "src/pkg/core/engine.py"))

    def test_double_star_leading(self) -> None:
        self.assertTrue(glob_match("**/app.py", "app.py"))
        self.assertTrue(glob_match("**/app.py", "a/b/app.py"))

    def test_double_star_trailing_matches_contents(self) -> None:
        self.assertTrue(glob_match("docs/**", "docs/a/b/c.md"))
        self.assertTrue(glob_match("docs/**", "docs/x"))

    def test_double_star_alone_matches_any_path(self) -> None:
        self.assertTrue(glob_match("**", "a"))
        self.assertTrue(glob_match("**", "a/b/c"))

    def test_double_star_does_not_match_outside_prefix(self) -> None:
        self.assertFalse(glob_match("src/**/app.py", "tests/app.py"))

    def test_double_star_requires_full_segment_name(self) -> None:
        self.assertFalse(glob_match("src/**/app.py", "src/pkg/xapp.py"))

    def test_double_star_matches_zero_or_more_without_matching_wrong_suffix(self) -> None:
        self.assertFalse(glob_match("**/app.py", "app.pyc"))


class TestDotfileRules(unittest.TestCase):
    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(glob_match("*", ".hidden"))

    def test_question_does_not_match_leading_dot(self) -> None:
        self.assertFalse(glob_match("?hidden", ".hidden"))

    def test_negated_class_does_not_match_leading_dot(self) -> None:
        self.assertFalse(glob_match("[!a]hidden", ".hidden"))

    def test_positive_class_with_dot_matches_leading_dot(self) -> None:
        self.assertTrue(glob_match("[.a]hidden", ".hidden"))
        self.assertFalse(glob_match("[ab]hidden", ".hidden"))

    def test_explicit_dot_matches_leading_dot(self) -> None:
        self.assertTrue(glob_match(".hidden", ".hidden"))
        self.assertTrue(glob_match(".*", ".hidden"))

    def test_star_matches_leading_dot_after_first_char(self) -> None:
        self.assertTrue(glob_match("a*", "a.hidden"))

    def test_double_star_does_not_descend_into_dot_dirs(self) -> None:
        self.assertFalse(glob_match("src/**/x.py", "src/.cache/x.py"))

    def test_explicit_dot_directory_is_reachable(self) -> None:
        self.assertTrue(glob_match("src/.cache/x.py", "src/.cache/x.py"))
        self.assertTrue(glob_match("src/.*/x.py", "src/.cache/x.py"))


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/*.py"), GlobRule("src/*.py", True))

    def test_rule_is_frozen_dataclass(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_rule_matches(self) -> None:
        self.assertTrue(GlobRule("src/**").matches("src/a/b.py"))
        self.assertFalse(GlobRule("src/**").matches("docs/a.py"))

    def test_parse_rules_preserves_order(self) -> None:
        rules = parse_rules(["a/**", "!a/b/*", "a/b/c"])
        self.assertEqual(
            rules,
            (GlobRule("a/**"), GlobRule("a/b/*", True), GlobRule("a/b/c")),
        )

    def test_parse_rules_empty_iterable(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_bang_alone_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!a")

    def test_rule_with_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(b"a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_parse_rules_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules("a/b")  # type: ignore[arg-type]

    def test_parse_rules_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(3)  # type: ignore[arg-type]

    def test_parse_rules_rejects_bad_item_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(["a", 1])  # type: ignore[list-item]

    def test_parse_rules_rejects_malformed_item(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rules(["a", "../b"])


class TestGlobRuleValidation(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern=["a"])  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_negated_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]

    def test_malformed_pattern_rejected_on_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("src/[abc")

    def test_pattern_with_leading_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("!a")


class TestNegation(unittest.TestCase):
    def test_negation_removes_matches(self) -> None:
        got = path_glob(FILES, ["src/**", "!src/pkg/**"])
        self.assertIn("src/app.py", got)
        self.assertNotIn("src/pkg/core/engine.py", got)
        self.assertNotIn("src/pkg/__init__.py", got)

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(
            path_glob(["a/b.py"], ["a/*.py", "!a/b.py", "a/b.py"]),
            ("a/b.py",),
        )

    def test_reinclusion_after_negation(self) -> None:
        self.assertEqual(
            path_glob(["a/b.py", "a/c.py"], ["a/*.py", "!a/*.py", "a/c.py"]),
            ("a/c.py",),
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["a.py"], ["!a.py", "*.py"]), ("a.py",))

    def test_only_negative_rules_select_nothing(self) -> None:
        self.assertEqual(path_glob(FILES, ["!*"]), ())

    def test_negation_accepts_glob_rule_objects(self) -> None:
        got = path_glob(["a/x", "a/y"], [GlobRule("a/*"), GlobRule("a/y", True)])
        self.assertEqual(got, ("a/x",))


class TestPathGlob(unittest.TestCase):
    def test_sorted_output(self) -> None:
        got = path_glob(["z.py", "a.py", "m/q.py"], ["**"])
        self.assertEqual(got, ("a.py", "m/q.py", "z.py"))

    def test_sorting_is_codepoint_order(self) -> None:
        got = path_glob(["b", "B", "a_", "a-"], ["*"])
        self.assertEqual(got, ("B", "a-", "a_", "b"))

    def test_deduplicates(self) -> None:
        self.assertEqual(path_glob(["a.py", "a.py"], ["*.py"]), ("a.py",))

    def test_order_of_input_does_not_affect_result(self) -> None:
        a = path_glob(FILES, ["**/*.py", "!tests/**"])
        b = path_glob(list(reversed(FILES)), ["**/*.py", "!tests/**"])
        self.assertEqual(a, b)

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["a"], ["a"]), tuple)

    def test_empty_paths(self) -> None:
        self.assertEqual(path_glob([], ["**"]), ())

    def test_empty_rules(self) -> None:
        self.assertEqual(path_glob(["a"], []), ())

    def test_no_matches(self) -> None:
        self.assertEqual(path_glob(["a/b"], ["c/*"]), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(path_glob((p for p in ["a", "b"]), ("*",)), ("a", "b"))

    def test_dotfiles_excluded_by_star(self) -> None:
        self.assertEqual(path_glob([".hidden", "v"], ["*"]), ("v",))

    def test_paths_are_validated_even_when_unmatched(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a", "../escape"], ["a"])


class TestValidatePath(unittest.TestCase):
    def test_returns_valid_path(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")

    def test_rejects_non_str(self) -> None:
        for value in (None, b"a", 1, ["a"], ("a",)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                validate_path(value)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_rejects_parent_traversal(self) -> None:
        for bad in ("..", "../x", "a/../b", "a/.."):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_backslash_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("..\\x")

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("./a")

    def test_rejects_empty_segment(self) -> None:
        for bad in ("a//b", "a/", "a/b/"):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_nul_and_control_chars(self) -> None:
        for bad in ("a\x00b", "a\nb", "a\tb", "a\x7fb"):
            with self.subTest(path=repr(bad)), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_too_long(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a" * (MAX_TEXT_LENGTH + 1))

    def test_accepts_max_length(self) -> None:
        self.assertEqual(validate_path("a" * MAX_TEXT_LENGTH), "a" * MAX_TEXT_LENGTH)

    def test_dot_inside_name_is_fine(self) -> None:
        self.assertEqual(validate_path("a..b/.c"), "a..b/.c")


class TestValidatePattern(unittest.TestCase):
    def test_returns_valid_pattern(self) -> None:
        self.assertEqual(validate_pattern("src/**/*.py"), "src/**/*.py")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_pattern(None)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_rejects_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a/../../etc")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("/a/*")

    def test_rejects_unclosed_bracket(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[bc")

    def test_rejects_unmatched_close_bracket(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a]b")

    def test_rejects_empty_bracket_body(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[!]")

    def test_rejects_reversed_range(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("[z-a]")

    def test_rejects_double_star_inside_segment(self) -> None:
        for bad in ("a**", "**b", "x/a**b/y"):
            with self.subTest(pattern=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_leading_bang(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("!a")

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a\\*")

    def test_rejects_run_of_stars_inside_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a***b")


class TestInvalidInputs(unittest.TestCase):
    def test_path_glob_rejects_string_as_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("a.py", ["*"])  # type: ignore[arg-type]

    def test_path_glob_rejects_bytes_as_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(b"a.py", ["*"])  # type: ignore[arg-type]

    def test_path_glob_rejects_none_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(None, ["*"])  # type: ignore[arg-type]

    def test_path_glob_rejects_none_rules(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a"], None)  # type: ignore[arg-type]

    def test_path_glob_rejects_string_as_rules(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a"], "*")  # type: ignore[arg-type]

    def test_path_glob_rejects_non_str_path_item(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a", ["b"]], ["*"])  # type: ignore[list-item]

    def test_path_glob_rejects_non_str_path_item_hashable(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a", 3], ["*"])  # type: ignore[list-item]

    def test_path_glob_rejects_list_path_item_without_crashing_set(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([["nested", "list"]], ["*"])  # type: ignore[list-item]

    def test_path_glob_rejects_bad_rule_type(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a"], [1])  # type: ignore[list-item]

    def test_path_glob_rejects_malformed_rule(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["a[b"])

    def test_path_glob_rejects_none_item_in_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([None], ["*"])  # type: ignore[list-item]

    def test_glob_match_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            glob_match(None, "a")  # type: ignore[arg-type]

    def test_glob_match_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            glob_match("a", ["a"])  # type: ignore[arg-type]

    def test_glob_match_rejects_traversal_path(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("*", "../a")

    def test_glob_match_rejects_malformed_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a[", "a")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
