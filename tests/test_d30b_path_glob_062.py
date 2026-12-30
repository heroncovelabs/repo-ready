import dataclasses
import unittest

from repo_ready.d30b_path_glob_062 import (
    GlobError,
    GlobPattern,
    GlobRule,
    RuleSet,
    match_path,
    select_paths,
    validate_path,
)


class TestSegmentWildcards(unittest.TestCase):
    def test_literal_match_is_exact(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/a.pyc"))
        self.assertFalse(match_path("a.py", "src/a.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/.py.py"))
        self.assertTrue(match_path("*", "x"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_path("src/a*", "src/a"))

    def test_question_mark_matches_exactly_one_char(self) -> None:
        self.assertTrue(match_path("?.txt", "a.txt"))
        self.assertFalse(match_path("?.txt", ".txt"))
        self.assertFalse(match_path("?.txt", "ab.txt"))
        self.assertFalse(match_path("a?b", "a/b"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(c)$.txt", "a+b(c)$.txt"))
        self.assertFalse(match_path("a.b", "axb"))

    def test_escape_makes_wildcards_literal(self) -> None:
        self.assertTrue(match_path(r"\*.txt", "*.txt"))
        self.assertFalse(match_path(r"\*.txt", "a.txt"))
        self.assertTrue(match_path(r"a\?", "a?"))
        self.assertTrue(match_path(r"\!x", "!x"))


class TestBrackets(unittest.TestCase):
    def test_set_and_range_boundaries(self) -> None:
        for name in ("a", "c", "x"):
            self.assertTrue(match_path("[a-cx]", name), name)
        for name in ("d", "w", "A", "ab"):
            self.assertFalse(match_path("[a-cx]", name), name)

    def test_single_char_range(self) -> None:
        self.assertTrue(match_path("[a-a]", "a"))
        self.assertFalse(match_path("[a-a]", "b"))

    def test_negated_set(self) -> None:
        self.assertTrue(match_path("f[!0-9]", "fx"))
        self.assertFalse(match_path("f[!0-9]", "f5"))

    def test_negated_set_never_matches_separator(self) -> None:
        self.assertFalse(match_path("a[!x]b", "a/b"))

    def test_literal_close_bracket_dash_and_caret(self) -> None:
        self.assertTrue(match_path("[]a]", "]"))
        self.assertTrue(match_path("[!]]", "x"))
        self.assertFalse(match_path("[!]]", "]"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[-a]", "-"))
        self.assertTrue(match_path("[^]", "^"))
        self.assertTrue(match_path(r"[\]]", "]"))

    def test_escaped_range_endpoint(self) -> None:
        for name in ("+", ",", "-"):
            self.assertTrue(match_path(r"[+-\-]", name), name)
        self.assertFalse(match_path(r"[+-\-]", "x"))

    def test_malformed_brackets_rejected(self) -> None:
        for pattern in ("[", "[]", "[!]", "[abc", "a[b/c]d", "[z-a]", "[[:alpha:]]", "[\\"):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobPattern(pattern)


class TestRecursive(unittest.TestCase):
    def test_leading_double_star_matches_zero_or_more_segments(self) -> None:
        for path in ("a.py", "x/a.py", "x/y/z/a.py"):
            self.assertTrue(match_path("**/a.py", path), path)
        self.assertFalse(match_path("**/a.py", "x/b.py"))

    def test_middle_double_star(self) -> None:
        for path in ("src/t.py", "src/a/t.py", "src/a/b/t.py"):
            self.assertTrue(match_path("src/**/t.py", path), path)
        self.assertFalse(match_path("src/**/t.py", "lib/src/t.py"))
        self.assertFalse(match_path("src/**/t.py", "srcx/t.py"))

    def test_trailing_double_star_requires_a_child(self) -> None:
        self.assertTrue(match_path("build/**", "build/a"))
        self.assertTrue(match_path("build/**", "build/a/b"))
        self.assertFalse(match_path("build/**", "build"))
        self.assertFalse(match_path("build/**", "buildx/a"))

    def test_lone_double_star_matches_everything_visible(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))
        self.assertFalse(match_path("**", ".git/config"))

    def test_repeated_double_star_collapses(self) -> None:
        self.assertEqual(GlobPattern("**/**/a").matches("a"), GlobPattern("**/a").matches("a"))
        self.assertTrue(match_path("a/**/**/b", "a/x/y/b"))

    def test_double_star_inside_segment_rejected(self) -> None:
        for pattern in ("a**", "**b/c", "x/***", "a/b**c"):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobPattern(pattern)


class TestHiddenSegments(unittest.TestCase):
    def test_wildcards_do_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertFalse(match_path("**/x", ".cache/x"))
        self.assertFalse(match_path("src/*/x", "src/.hidden/x"))

    def test_explicit_dot_matches(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(r"\.env", ".env"))
        self.assertTrue(match_path(".cache/**", ".cache/a/b"))
        self.assertTrue(match_path("*.env", "a.env"))


class TestPathValidation(unittest.TestCase):
    def test_valid_path_returned_unchanged(self) -> None:
        self.assertEqual(validate_path("a"), "a")
        self.assertEqual(validate_path(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(validate_path("..a/b..c"), "..a/b..c")

    def test_traversal_and_malformed_paths_rejected(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "..",
            "../x",
            "a/../b",
            "a/..",
            ".",
            "./a",
            "a/./b",
            "a//b",
            "a/",
            "a\\b",
            "..\\x",
            "a\nb",
            "a\n",
            "a\x00b",
            "a\x7f",
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_non_string_path_rejected(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(GlobError):
                validate_path(value)  # type: ignore[arg-type]

    def test_match_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "../secret")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestPatternValidation(unittest.TestCase):
    def test_malformed_patterns_rejected(self) -> None:
        bad = ["", "/abs/*", "../*", "a/../*", "./*", "a//*", "a/", "*\n", "a\tb", "a\\", "!a"]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobPattern(pattern)

    def test_non_string_pattern_rejected(self) -> None:
        for value in (None, 3, b"*"):
            with self.subTest(value=value), self.assertRaises(GlobError):
                GlobPattern(value)  # type: ignore[arg-type]

    def test_pattern_is_frozen_and_comparable(self) -> None:
        pattern = GlobPattern("src/*.py")
        self.assertEqual(pattern, GlobPattern("src/*.py"))
        self.assertEqual(repr(pattern), "GlobPattern(source='src/*.py')")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.source = "x"  # type: ignore[misc]


class TestRules(unittest.TestCase):
    def test_parse_positive_and_negated(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule(GlobPattern("*.py"), False))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule(GlobPattern("*.py"), True))

    def test_malformed_rules_rejected(self) -> None:
        for text in ("", "!", "!!a", " a", "a ", "a\n", "! a", "!/abs", "!../x"):
            with self.subTest(text=text), self.assertRaises(GlobError):
                GlobRule.parse(text)

    def test_rule_fields_type_checked(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("*.py")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule(GlobPattern("*.py"), 1)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule.parse(None)  # type: ignore[arg-type]

    def test_ruleset_requires_tuple_of_rules(self) -> None:
        with self.assertRaises(GlobError):
            RuleSet([GlobRule.parse("a")])  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            RuleSet(("a",))  # type: ignore[arg-type]

    def test_from_lines_reports_index(self) -> None:
        with self.assertRaises(GlobError) as ctx:
            RuleSet.from_lines(["*.py", "ok/*", "../x"])
        self.assertTrue(str(ctx.exception).startswith("rule 2: "))

    def test_from_lines_rejects_bare_string(self) -> None:
        with self.assertRaises(GlobError):
            RuleSet.from_lines("*.py")

    def test_last_matching_rule_wins(self) -> None:
        rules = RuleSet.from_lines(["**/*.py", "!tests/**", "tests/keep.py"])
        self.assertTrue(rules.selects("src/a.py"))
        self.assertFalse(rules.selects("tests/test_a.py"))
        self.assertTrue(rules.selects("tests/keep.py"))
        self.assertFalse(rules.selects("README.md"))

    def test_empty_ruleset_selects_nothing(self) -> None:
        self.assertFalse(RuleSet().selects("a"))
        self.assertEqual(RuleSet().select(["a", "b"]), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(["!*"], ["a", "b"]), ())


class TestSelectPaths(unittest.TestCase):
    def test_sorted_unique_results(self) -> None:
        paths = ["src/b.py", "src/a.py", "src/a.py", "README.md", "src/pkg/c.py"]
        self.assertEqual(
            select_paths(["**/*.py"], paths),
            ("src/a.py", "src/b.py", "src/pkg/c.py"),
        )

    def test_order_is_segment_wise(self) -> None:
        self.assertEqual(select_paths(["**"], ["a-b", "a/b", "a"]), ("a", "a/b", "a-b"))

    def test_result_independent_of_input_order(self) -> None:
        paths = ["z/1", "a/2", "m/3", "a/1", "b"]
        rules = ["**", "!m/**"]
        expected = ("a/1", "a/2", "b", "z/1")
        self.assertEqual(select_paths(rules, paths), expected)
        self.assertEqual(select_paths(rules, list(reversed(paths))), expected)
        self.assertEqual(select_paths(rules, iter(sorted(paths))), expected)

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], []), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths([], ["a"]), ())

    def test_invalid_path_in_list_rejected(self) -> None:
        for bad in ("../x", "", "/a", "a//b", None):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                select_paths(["**"], ["ok", bad])  # type: ignore[list-item]

    def test_invalid_path_rejected_even_when_unmatched(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["*.py"], ["a.py", "x/../y.txt"])

    def test_bare_string_paths_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["*"], "abc")

    def test_invalid_rule_in_list_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["**", "a**"], ["a"])


if __name__ == "__main__":
    unittest.main()
