import unittest

from repo_ready.d30a_path_glob_032 import (
    GlobError,
    GlobRule,
    filter_paths,
    match_path,
    parse_rule,
    sort_paths,
    validate_path,
)


class MatchPathTests(unittest.TestCase):
    def test_literal_pattern(self):
        self.assertTrue(match_path("src/app.py", "src/app.py"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))
        self.assertFalse(match_path("src/app.py", "lib/src/app.py"))

    def test_star_stays_within_a_segment(self):
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))
        self.assertTrue(match_path("*", "README"))
        self.assertTrue(match_path("a*", "a"))

    def test_question_mark_matches_one_character(self):
        self.assertTrue(match_path("file?.txt", "file1.txt"))
        self.assertFalse(match_path("file?.txt", "file.txt"))
        self.assertFalse(match_path("file?.txt", "file12.txt"))

    def test_bracket_expressions(self):
        self.assertTrue(match_path("v[0-9].txt", "v7.txt"))
        self.assertFalse(match_path("v[0-9].txt", "va.txt"))
        self.assertTrue(match_path("v[!0-9].txt", "va.txt"))
        self.assertTrue(match_path("v[^0-9].txt", "va.txt"))
        self.assertFalse(match_path("v[!0-9].txt", "v7.txt"))
        self.assertTrue(match_path("[abc]", "b"))
        self.assertFalse(match_path("[abc]", "d"))

    def test_bracket_literal_close_and_dash(self):
        self.assertTrue(match_path("[]a]", "]"))
        self.assertTrue(match_path("[!]a]", "b"))
        self.assertFalse(match_path("[!]a]", "]"))
        self.assertTrue(match_path("[-a]", "-"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertFalse(match_path("[a-c]", "-"))
        self.assertTrue(match_path("[a\\-c]", "-"))
        self.assertFalse(match_path("[a\\-c]", "b"))

    def test_range_boundaries_are_inclusive(self):
        self.assertTrue(match_path("[a-c]", "a"))
        self.assertTrue(match_path("[a-c]", "c"))
        self.assertFalse(match_path("[a-c]", "d"))
        self.assertTrue(match_path("[a-a]", "a"))

    def test_escapes_make_wildcards_literal(self):
        self.assertTrue(match_path("a\\*b", "a*b"))
        self.assertFalse(match_path("a\\*b", "axb"))
        self.assertTrue(match_path("\\[x]", "[x]"))
        self.assertTrue(match_path("q\\?", "q?"))
        self.assertFalse(match_path("q\\?", "qa"))

    def test_regex_metacharacters_are_literal(self):
        self.assertTrue(match_path("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(match_path("a.b", "axb"))

    def test_leading_dot_needs_a_literal_dot(self):
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path("\\.env", ".env"))
        self.assertTrue(match_path("a*", "a.b"))

    def test_globstar_matches_zero_or_more_segments(self):
        self.assertTrue(match_path("**/*.py", "app.py"))
        self.assertTrue(match_path("**/*.py", "src/pkg/app.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertFalse(match_path("src/**/test_*.py", "lib/test_a.py"))
        self.assertTrue(match_path("docs/**", "docs"))
        self.assertTrue(match_path("docs/**", "docs/a/b.md"))
        self.assertTrue(match_path("**", "a/b/c"))
        self.assertTrue(match_path("**/**/x", "x"))

    def test_globstar_skips_hidden_segments(self):
        self.assertFalse(match_path("**/*.yml", ".github/ci.yml"))
        self.assertTrue(match_path(".github/**/*.yml", ".github/workflows/ci.yml"))
        self.assertFalse(match_path("**", ".git/config"))

    def test_invalid_paths_are_rejected(self):
        for path in ["", "/etc/passwd", "a/../b", "..", "../a", "a/..", "a//b",
                     "a/", "./a", "a/./b", "a\\b", "a\nb", "a\n", "a\x00b", "a\x7f"]:
            with self.subTest(path=path), self.assertRaises(GlobError):
                match_path("**", path)
        for path in [None, 3, b"a", ["a"]]:
            with self.subTest(path=path), self.assertRaises(GlobError):
                match_path("**", path)

    def test_invalid_patterns_are_rejected(self):
        for pattern in ["", "/abs/*", "../*", "a/../b", "**/..", "a//b", "a/",
                        "./a", "a/./b", "a**", "**b", "a/***/b", "x\\", "[abc",
                        "[", "[]", "[!]", "[z-a]", "[9-0]", "[[:alpha:]]",
                        "[[.a.]]", "[[=a=]]", "a\\/b", "a\nb", "*\n", "a\tb"]:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                match_path(pattern, "a")
        for pattern in [None, 1, b"*"]:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                match_path(pattern, "a")


class RuleTests(unittest.TestCase):
    def test_parse_plain_and_negated_rules(self):
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_bang_is_a_literal_pattern(self):
        rule = parse_rule("\\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))

    def test_rule_matches_ignores_negation(self):
        self.assertTrue(parse_rule("!*.py").matches("a.py"))

    def test_invalid_rules_are_rejected(self):
        for text in ["!", "!!a", "!/a", "!a/../b", None, 7]:
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)

    def test_negated_flag_must_be_bool(self):
        with self.assertRaises(GlobError):
            GlobRule("*", negated=1)

    def test_rules_are_hashable_and_comparable(self):
        self.assertEqual(len({GlobRule("a"), GlobRule("a"), GlobRule("a", True)}), 2)


class FilterPathsTests(unittest.TestCase):
    PATHS = [
        "src/app.py",
        "src/app_test.py",
        "src/pkg/util.py",
        "docs/index.md",
        "README.md",
        ".github/ci.yml",
    ]

    def test_selects_matching_paths(self):
        self.assertEqual(
            filter_paths(["**/*.py"], self.PATHS),
            ("src/app.py", "src/app_test.py", "src/pkg/util.py"),
        )

    def test_last_match_wins(self):
        rules = ["**/*.py", "!**/*_test.py"]
        self.assertEqual(filter_paths(rules, self.PATHS), ("src/app.py", "src/pkg/util.py"))
        rules = ["!**/*_test.py", "**/*.py"]
        self.assertEqual(
            filter_paths(rules, self.PATHS),
            ("src/app.py", "src/app_test.py", "src/pkg/util.py"),
        )

    def test_negation_can_be_reincluded(self):
        rules = ["src/**", "!src/pkg/**", "src/pkg/util.py"]
        self.assertEqual(
            filter_paths(rules, self.PATHS),
            ("src/app.py", "src/app_test.py", "src/pkg/util.py"),
        )

    def test_only_negations_select_nothing(self):
        self.assertEqual(filter_paths(["!*.md"], self.PATHS), ())

    def test_accepts_compiled_rules(self):
        rules = [GlobRule("*.md"), GlobRule("README.md", negated=True)]
        self.assertEqual(filter_paths(rules, self.PATHS), ())
        self.assertEqual(filter_paths([GlobRule("**/*.md")], self.PATHS),
                         ("README.md", "docs/index.md"))

    def test_empty_inputs(self):
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths((), iter(())), ())

    def test_result_is_deduplicated_and_order_independent(self):
        paths = ["b/x", "a-b", "a/b", "a/b", "a"]
        forward = filter_paths(["**"], paths)
        backward = filter_paths(["**"], list(reversed(paths)))
        self.assertEqual(forward, ("a", "a/b", "a-b", "b/x"))
        self.assertEqual(forward, backward)

    def test_rejects_malformed_paths_even_when_unmatched(self):
        for path in ["../secret", "/abs", "a//b", "a\\b", "", None]:
            with self.subTest(path=path), self.assertRaises(GlobError):
                filter_paths(["*.py"], ["ok.py", path])

    def test_rejects_malformed_rules(self):
        for rule in ["", "!", "../*", None]:
            with self.subTest(rule=rule), self.assertRaises(GlobError):
                filter_paths(["*.py", rule], ["ok.py"])

    def test_rejects_non_iterable_or_string_collections(self):
        for rules, paths in [("*.py", ["a.py"]), (["*.py"], "a.py"),
                             (None, ["a.py"]), (["*.py"], 5), (["*"], b"a")]:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(GlobError):
                filter_paths(rules, paths)


class SortAndValidateTests(unittest.TestCase):
    def test_sort_paths_is_segment_wise(self):
        self.assertEqual(
            sort_paths(["a-b", "a/b", "a", "B", "a/b"]),
            ("B", "a", "a/b", "a-b"),
        )

    def test_sort_paths_empty(self):
        self.assertEqual(sort_paths([]), ())

    def test_sort_paths_rejects_invalid(self):
        with self.assertRaises(GlobError):
            sort_paths(["a", "../b"])
        with self.assertRaises(GlobError):
            sort_paths("ab")

    def test_validate_path_returns_valid_path(self):
        self.assertEqual(validate_path("a/b c/.d"), "a/b c/.d")
        self.assertEqual(validate_path("..a/b..."), "..a/b...")

    def test_error_is_a_value_error(self):
        self.assertTrue(issubclass(GlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
