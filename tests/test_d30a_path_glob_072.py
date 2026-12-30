"""Deterministic unit tests for repo_ready.d30a_path_glob_072."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_path_glob_072 import (
    GlobMatch,
    GlobRule,
    PathGlobError,
    filter_paths,
    match_path,
    parse_rule,
    resolve_matches,
    validate_path,
)


class MatchPathHappyTests(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/app.py", "src/other.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(match_path("src/a*", "src/a"))
        self.assertTrue(match_path("x*y", "xy"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))

    def test_question_matches_single_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))

    def test_question_does_not_match_separator(self) -> None:
        self.assertFalse(match_path("a?b", "a/b"))

    def test_bracket_set(self) -> None:
        self.assertTrue(match_path("file[ab].txt", "filea.txt"))
        self.assertFalse(match_path("file[ab].txt", "filec.txt"))

    def test_bracket_range(self) -> None:
        self.assertTrue(match_path("v[0-9].md", "v7.md"))
        self.assertFalse(match_path("v[0-9].md", "va.md"))

    def test_bracket_negation_with_bang_and_caret(self) -> None:
        self.assertTrue(match_path("x[!0-9]", "xa"))
        self.assertFalse(match_path("x[!0-9]", "x5"))
        self.assertTrue(match_path("x[^0-9]", "xa"))
        self.assertFalse(match_path("x[^0-9]", "x5"))

    def test_bracket_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("a[]]b", "a]b"))

    def test_bracket_escaped_member(self) -> None:
        self.assertTrue(match_path(r"a[\]x]b", "a]b"))
        self.assertTrue(match_path(r"a[\]x]b", "axb"))

    def test_bracket_dash_at_end_is_literal(self) -> None:
        self.assertTrue(match_path("a[x-]b", "a-b"))
        self.assertTrue(match_path("a[x-]b", "axb"))

    def test_backslash_escapes_metacharacter(self) -> None:
        self.assertTrue(match_path(r"a\*b", "a*b"))
        self.assertFalse(match_path(r"a\*b", "axb"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("a/**/b", "a/b"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("a/**/b", "a/x/y/z/b"))

    def test_double_star_alone_matches_everything(self) -> None:
        self.assertTrue(match_path("**", "a/b/c.py"))
        self.assertTrue(match_path("**", "top.py"))

    def test_trailing_double_star_matches_descendants(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b.py"))
        self.assertFalse(match_path("src/**", "docs/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/conftest.py", "conftest.py"))
        self.assertTrue(match_path("**/conftest.py", "tests/unit/conftest.py"))
        self.assertFalse(match_path("**/conftest.py", "tests/unit/other.py"))

    def test_double_star_inside_segment_acts_as_star(self) -> None:
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "a/b"))

    def test_double_star_does_not_match_dot_directory(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))
        self.assertFalse(match_path("src/**", "src/.hidden/x.py"))

    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", "xenv"))

    def test_literal_dot_matches_leading_dot(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))

    def test_star_matches_dot_in_middle_of_name(self) -> None:
        self.assertTrue(match_path("app*", "app.py"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_path_longer_than_pattern(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_star_segment_does_not_match_extra_segments(self) -> None:
        self.assertFalse(match_path("*/x", "a/b/x"))
        self.assertTrue(match_path("*/x", "a/x"))

    def test_pathological_pattern_is_fast(self) -> None:
        pattern = "**/" * 30 + "x"
        path = "/".join(["a"] * 200) + "/y"
        self.assertFalse(match_path(pattern, path))


class MatchPathErrorTests(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            match_path(["a"], "a")  # type: ignore[arg-type]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]

    def test_none_pattern_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_unclosed_bracket_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a[bc", "abc")

    def test_reversed_range_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("[z-a]", "b")

    def test_empty_bracket_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a[!]", "a")

    def test_trailing_backslash_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a\\", "a")

    def test_pattern_with_empty_segment_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a//b", "a/b")

    def test_absolute_pattern_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("/etc/*", "etc/x")

    def test_pattern_traversal_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../x", "x")

    def test_pattern_dot_segment_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("./x", "x")

    def test_pattern_control_character_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a\nb", "a")


class ValidatePathTests(unittest.TestCase):
    def test_returns_valid_path_unchanged(self) -> None:
        self.assertEqual(validate_path("src/pkg/mod.py"), "src/pkg/mod.py")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(b"a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_path(None)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_rejects_parent_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/../../b")

    def test_rejects_bare_parent(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("..")

    def test_rejects_current_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/./b")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a//b")

    def test_rejects_trailing_separator(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/")

    def test_rejects_backslash_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("..\\etc")

    def test_rejects_nul_and_control_characters(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")
        with self.assertRaises(PathGlobError):
            validate_path("a\tb")
        with self.assertRaises(PathGlobError):
            validate_path("a\x7fb")

    def test_rejects_traversal_in_match_path_input(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "a/../b")


class ParseRuleTests(unittest.TestCase):
    def test_plain_pattern_is_positive(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule(pattern="src/**", negated=False))

    def test_bang_prefix_is_negation(self) -> None:
        self.assertEqual(parse_rule("!src/**/*.pyc"), GlobRule(pattern="src/**/*.pyc", negated=True))

    def test_only_one_bang_is_stripped(self) -> None:
        self.assertEqual(parse_rule("!!x"), GlobRule(pattern="!x", negated=True))

    def test_bang_alone_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_empty_rule_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_non_str_rule_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_invalid_pattern_in_rule_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!a[")

    def test_glob_rule_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern=3)  # type: ignore[arg-type]

    def test_glob_rule_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]

    def test_glob_rule_rejects_empty_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="")

    def test_glob_rule_is_frozen(self) -> None:
        rule = GlobRule(pattern="a")
        with self.assertRaises(FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]


class ResolveMatchesTests(unittest.TestCase):
    def test_positive_rule_keeps_matches_sorted(self) -> None:
        result = resolve_matches(["src/**/*.py"], ["src/b.py", "src/a/c.py", "docs/x.md"])
        self.assertEqual(
            result,
            (
                GlobMatch(path="src/a/c.py", rule_index=0),
                GlobMatch(path="src/b.py", rule_index=0),
            ),
        )

    def test_negation_removes_earlier_match(self) -> None:
        paths = ["src/a.py", "src/gen/b.py"]
        self.assertEqual(filter_paths(["src/**", "!src/gen/**"], paths), ("src/a.py",))

    def test_later_positive_rule_reincludes(self) -> None:
        paths = ["src/a.py", "src/gen/keep.py"]
        rules = ["src/**", "!src/gen/**", "src/gen/keep.py"]
        self.assertEqual(filter_paths(rules, paths), ("src/a.py", "src/gen/keep.py"))

    def test_last_matching_rule_index_is_reported(self) -> None:
        result = resolve_matches(["**", "src/**"], ["src/a.py"])
        self.assertEqual(result, (GlobMatch(path="src/a.py", rule_index=1),))

    def test_unmatched_paths_are_dropped(self) -> None:
        self.assertEqual(filter_paths(["*.py"], ["a.md"]), ())

    def test_negation_only_keeps_nothing(self) -> None:
        self.assertEqual(filter_paths(["!**"], ["a.py"]), ())

    def test_duplicate_paths_are_reported_once(self) -> None:
        self.assertEqual(filter_paths(["*.py"], ["b.py", "a.py", "b.py"]), ("a.py", "b.py"))

    def test_output_is_independent_of_input_order(self) -> None:
        a = filter_paths(["**"], ["z", "a", "m/x"])
        b = filter_paths(["**"], ["m/x", "m/x", "a", "z"])
        self.assertEqual(a, b)
        self.assertEqual(a, ("a", "m/x", "z"))

    def test_strings_and_glob_rules_mix(self) -> None:
        rules = [GlobRule(pattern="src/**"), "!src/x.py"]
        self.assertEqual(filter_paths(rules, ["src/x.py", "src/y.py"]), ("src/y.py",))

    def test_empty_rules_keep_nothing(self) -> None:
        self.assertEqual(filter_paths([], ["a.py"]), ())

    def test_empty_paths_give_empty_result(self) -> None:
        self.assertEqual(filter_paths(["**"], []), ())

    def test_tuple_inputs_are_accepted(self) -> None:
        self.assertEqual(filter_paths(("*.py",), ("a.py",)), ("a.py",))

    def test_set_of_paths_is_accepted_and_sorted(self) -> None:
        self.assertEqual(filter_paths(["*"], {"b", "a"}), ("a", "b"))

    def test_generator_of_paths_is_accepted(self) -> None:
        self.assertEqual(filter_paths(["*"], (p for p in ["b", "a"])), ("a", "b"))

    def test_results_are_tuples_of_match_records(self) -> None:
        result = resolve_matches(["*"], ["a"])
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[0], GlobMatch)


class ResolveMatchesErrorTests(unittest.TestCase):
    def test_rules_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths("*.py", ["a.py"])  # type: ignore[arg-type]

    def test_rules_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(None, ["a.py"])  # type: ignore[arg-type]

    def test_rule_item_must_be_str_or_glob_rule(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths([["*.py"]], ["a.py"])  # type: ignore[list-item]

    def test_rule_item_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths([None], ["a.py"])  # type: ignore[list-item]

    def test_bad_rule_is_rejected_even_without_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a[", "*"], [])

    def test_empty_rule_string_is_rejected_even_without_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths([""], [])

    def test_paths_must_not_be_a_single_string(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["*"], "a.py")  # type: ignore[arg-type]

    def test_paths_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["*"], b"a.py")  # type: ignore[arg-type]

    def test_paths_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["*"], 5)  # type: ignore[arg-type]

    def test_path_item_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["*"], ["a.py", 3])  # type: ignore[list-item]

    def test_path_item_list_is_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["*"], [["a.py"]])  # type: ignore[list-item]

    def test_path_item_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["*"], [None])  # type: ignore[list-item]

    def test_invalid_path_is_rejected_even_when_rules_drop_it(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["*.md"], ["a.py", "../escape.md"])

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["/etc/passwd"])

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], [""])

    def test_bool_is_not_a_valid_path(self) -> None:
        with self.assertRaises(TypeError):
            filter_paths(["**"], [True])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
