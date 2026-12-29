"""Deterministic tests for repo_ready.d29a_path_glob_122."""

from __future__ import annotations

import unittest

import dataclasses

from repo_ready.d29a_path_glob_122 import (
    GlobPattern,
    PathGlobError,
    match_path,
    parse_pattern,
    select_paths,
)


class LiteralAndWildcardTests(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertFalse(match_path("src/*.py", "src/.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(match_path("a*b", "ab"))

    def test_question_matches_exactly_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))

    def test_question_does_not_match_slash(self) -> None:
        self.assertFalse(match_path("a?b", "a/b"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("file+(1).txt", "file+(1).txt"))
        self.assertFalse(match_path("file+(1).txt", "file11.txt"))
        self.assertTrue(match_path("a|b^$", "a|b^$"))

    def test_path_longer_than_pattern_does_not_match(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))
        self.assertFalse(match_path("a/b/c", "a/b"))


class BracketAndEscapeTests(unittest.TestCase):
    def test_character_set(self) -> None:
        self.assertTrue(match_path("file[abc].txt", "fileb.txt"))
        self.assertFalse(match_path("file[abc].txt", "filed.txt"))

    def test_character_range(self) -> None:
        self.assertTrue(match_path("v[0-9].x", "v7.x"))
        self.assertFalse(match_path("v[0-9].x", "va.x"))

    def test_negated_set_with_bang_and_caret(self) -> None:
        self.assertTrue(match_path("f[!0-9]", "fx"))
        self.assertFalse(match_path("f[!0-9]", "f5"))
        self.assertTrue(match_path("f[^0-9]", "fx"))
        self.assertFalse(match_path("f[^0-9]", "f5"))

    def test_bracket_cannot_match_slash(self) -> None:
        self.assertFalse(match_path("a[!x]b", "a/b"))

    def test_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("x[]]", "x]"))

    def test_hyphen_at_end_is_literal(self) -> None:
        self.assertTrue(match_path("x[a-]", "x-"))
        self.assertTrue(match_path("x[a-]", "xa"))
        self.assertFalse(match_path("x[a-]", "xb"))

    def test_escaped_star_is_literal(self) -> None:
        self.assertTrue(match_path(r"a\*b", "a*b"))
        self.assertFalse(match_path(r"a\*b", "axb"))

    def test_escaped_bracket_is_literal(self) -> None:
        self.assertTrue(match_path(r"a\[b", "a[b"))

    def test_escaped_bang_at_start_is_literal(self) -> None:
        self.assertTrue(match_path(r"\!x", "!x"))
        self.assertEqual(parse_pattern(r"\!x"), GlobPattern(body=r"\!x", negated=False))


class DoubleStarTests(unittest.TestCase):
    def test_double_star_zero_segments(self) -> None:
        self.assertTrue(match_path("a/**/b", "a/b"))

    def test_double_star_one_segment(self) -> None:
        self.assertTrue(match_path("a/**/b", "a/x/b"))

    def test_double_star_many_segments(self) -> None:
        self.assertTrue(match_path("a/**/b", "a/x/y/z/b"))
        self.assertFalse(match_path("a/**/b", "a/x/y/z/c"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/*.py", "app.py"))
        self.assertTrue(match_path("**/*.py", "pkg/sub/app.py"))
        self.assertFalse(match_path("**/*.py", "pkg/app.txt"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertTrue(match_path("src/**", "src/a/b/c"))
        self.assertFalse(match_path("src/**", "docs/a"))

    def test_double_star_alone_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_inside_segment_is_plain_star(self) -> None:
        self.assertFalse(match_path("a**b", "a/x/b"))
        self.assertTrue(match_path("a**b", "axxb"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(match_path("a/**/**/b", "a/x/b"))
        self.assertTrue(match_path("a/**/**/b", "a/b"))

    def test_double_star_does_not_consume_dot_segment(self) -> None:
        self.assertFalse(match_path("**/x", ".hidden/x"))
        self.assertFalse(match_path("a/**/x", "a/.git/x"))

    def test_double_star_matches_after_dot_segment_when_literal(self) -> None:
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))

    def test_long_path_does_not_recurse(self) -> None:
        path = "/".join(["d"] * 5000) + "/f.txt"
        self.assertTrue(match_path("**/f.txt", path))
        self.assertTrue(match_path("**/d/**", path))


class DotfileRuleTests(unittest.TestCase):
    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("*.env", ".env"))

    def test_question_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("?env", ".env"))

    def test_bracket_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("[.]env", ".env"))

    def test_literal_leading_dot_matches(self) -> None:
        self.assertTrue(match_path(".env", ".env"))
        self.assertTrue(match_path(".*", ".env"))

    def test_escaped_leading_dot_matches(self) -> None:
        self.assertTrue(match_path(r"\.env", ".env"))

    def test_dot_inside_name_is_not_special(self) -> None:
        self.assertTrue(match_path("a*", "a.b"))


class ValidationTests(unittest.TestCase):
    def assertRejects(self, pattern: object, path: object = "a") -> None:
        with self.assertRaises(PathGlobError):
            match_path(pattern, path)  # type: ignore[arg-type]

    def test_pattern_must_be_string(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",), 1.5):
            self.assertRejects(bad)

    def test_path_must_be_string(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",), 2.0):
            self.assertRejects("a", bad)

    def test_empty_pattern_rejected(self) -> None:
        self.assertRejects("")

    def test_empty_path_rejected(self) -> None:
        self.assertRejects("a", "")

    def test_absolute_pattern_rejected(self) -> None:
        self.assertRejects("/etc/passwd", "etc/passwd")

    def test_absolute_path_rejected(self) -> None:
        self.assertRejects("*", "/etc/passwd")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        self.assertRejects("../secret")
        self.assertRejects("a/../b")
        self.assertRejects("a/..")

    def test_parent_segment_in_path_rejected(self) -> None:
        self.assertRejects("**", "a/../b")
        self.assertRejects("**", "../b")

    def test_dot_segment_rejected(self) -> None:
        self.assertRejects("./a")
        self.assertRejects("a/.")
        self.assertRejects("**", "a/./b")

    def test_empty_segments_rejected(self) -> None:
        self.assertRejects("a//b")
        self.assertRejects("a/")
        self.assertRejects("**", "a//b")
        self.assertRejects("**", "a/")

    def test_backslash_separator_in_path_rejected(self) -> None:
        self.assertRejects("**", "a\\b")
        self.assertRejects("**", "..\\secret")

    def test_nul_rejected_in_pattern_and_path(self) -> None:
        self.assertRejects("a\x00b")
        self.assertRejects("**", "a\x00b")

    def test_trailing_bare_escape_rejected(self) -> None:
        self.assertRejects("abc\\")

    def test_unclosed_bracket_rejected(self) -> None:
        self.assertRejects("a[bc")
        self.assertRejects("a[]")
        self.assertRejects("a[!]")

    def test_reversed_range_rejected(self) -> None:
        self.assertRejects("[z-a]")

    def test_unterminated_bracket_escape_rejected(self) -> None:
        self.assertRejects("[\\")

    def test_negated_pattern_rejected_by_match_path(self) -> None:
        self.assertRejects("!a")


class ParseAndDataclassTests(unittest.TestCase):
    def test_parse_plain_pattern(self) -> None:
        self.assertEqual(parse_pattern("src/**"), GlobPattern("src/**", False))

    def test_parse_negated_pattern(self) -> None:
        self.assertEqual(parse_pattern("!src/gen/**"), GlobPattern("src/gen/**", True))

    def test_double_bang_keeps_literal_bang(self) -> None:
        self.assertEqual(parse_pattern("!!x"), GlobPattern("!x", True))

    def test_parse_rejects_non_string(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.assertRaises(PathGlobError):
                parse_pattern(bad)  # type: ignore[arg-type]

    def test_parse_rejects_bare_bang(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_pattern("!")

    def test_parse_rejects_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_pattern("!../x")

    def test_glob_pattern_is_frozen(self) -> None:
        pattern = GlobPattern("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.body = "b"  # type: ignore[misc]

    def test_glob_pattern_validates_fields(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobPattern(body=None)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobPattern(body="a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobPattern(body="a[")

    def test_glob_pattern_matches(self) -> None:
        self.assertTrue(GlobPattern("src/**").matches("src/a/b.py"))
        self.assertFalse(GlobPattern("src/**").matches("docs/a.md"))


class SelectPathsTests(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], []), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths([], ["a"]), ())

    def test_no_match_returns_empty_tuple(self) -> None:
        self.assertEqual(select_paths(["docs/**"], ["src/a.py"]), ())

    def test_output_is_sorted_and_unique(self) -> None:
        result = select_paths(
            ["**/*.py", "src/*.py"],
            ["src/b.py", "src/a.py", "src/a.py", "lib/c.py"],
        )
        self.assertEqual(result, ("lib/c.py", "src/a.py", "src/b.py"))

    def test_sorting_is_codepoint_order(self) -> None:
        result = select_paths(["*"], ["b", "B", "a", "_"])
        self.assertEqual(result, ("B", "_", "a", "b"))

    def test_output_independent_of_input_order(self) -> None:
        paths = ["x/1", "x/2", "y/3"]
        first = select_paths(["**"], paths)
        second = select_paths(["**"], list(reversed(paths)))
        self.assertEqual(first, second)

    def test_negation_removes_matches(self) -> None:
        result = select_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_last_matching_rule_wins(self) -> None:
        result = select_paths(["!src/a.py", "src/**"], ["src/a.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_negation_without_positive_rule_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!src/**"], ["src/a.py"]), ())

    def test_reincluding_after_exclusion(self) -> None:
        result = select_paths(
            ["**/*.py", "!**/test_*.py", "tests/test_keep.py"],
            ["a/test_x.py", "a/mod.py", "tests/test_keep.py"],
        )
        self.assertEqual(result, ("a/mod.py", "tests/test_keep.py"))

    def test_generators_are_accepted(self) -> None:
        result = select_paths((p for p in ["*.py"]), (p for p in ["a.py", "b.txt"]))
        self.assertEqual(result, ("a.py",))

    def test_invalid_path_rejected_even_when_no_rule_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["docs/**"], ["src/a.py", "../escape"])

    def test_invalid_pattern_rejected_even_when_no_path(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["a[", "b"], [])

    def test_malformed_path_record_rejected(self) -> None:
        for bad in (None, 3, b"a.py", ["a.py"], ("a.py",)):
            with self.assertRaises(PathGlobError):
                select_paths(["**"], ["ok.py", bad])  # type: ignore[list-item]

    def test_malformed_rule_record_rejected(self) -> None:
        for bad in (None, 3, b"a", ["a"]):
            with self.assertRaises(PathGlobError):
                select_paths([bad], ["a"])  # type: ignore[list-item]

    def test_string_instead_of_iterable_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths("**", ["a"])
        with self.assertRaises(PathGlobError):
            select_paths(["**"], "a.py")
        with self.assertRaises(PathGlobError):
            select_paths(b"**", ["a"])  # type: ignore[arg-type]

    def test_non_iterable_arguments_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            select_paths(["**"], 5)  # type: ignore[arg-type]

    def test_bare_bang_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["!"], ["a"])

    def test_dotfiles_excluded_by_star_rule(self) -> None:
        self.assertEqual(select_paths(["*"], [".env", "app.py"]), ("app.py",))

    def test_error_type_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
