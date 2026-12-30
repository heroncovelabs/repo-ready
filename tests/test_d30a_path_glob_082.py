import dataclasses
import unittest

from repo_ready.d30a_path_glob_082 import (
    GlobRule,
    GlobRuleSet,
    PathGlobError,
    compile_pattern,
    filter_paths,
    match_path,
    path_sort_key,
    validate_path,
)


class TestSegmentWildcards(unittest.TestCase):
    def test_literal_pattern(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))
        self.assertFalse(match_path("src/app.py", "lib/src/app.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(match_path("*.py", "app.py"))
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("*.py", "src/app.py"))
        self.assertTrue(match_path("src/*", "src/x"))
        self.assertFalse(match_path("src/*", "src/x/y"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(1).txt", "a+b(1).txt"))
        self.assertFalse(match_path("a.b", "axb"))

    def test_escapes(self) -> None:
        self.assertTrue(match_path(r"\*.txt", "*.txt"))
        self.assertFalse(match_path(r"\*.txt", "a.txt"))
        self.assertTrue(match_path(r"q\?", "q?"))
        self.assertFalse(match_path(r"q\?", "qa"))


class TestBrackets(unittest.TestCase):
    def test_set_and_range(self) -> None:
        self.assertTrue(match_path("file[abc].txt", "fileb.txt"))
        self.assertFalse(match_path("file[abc].txt", "filed.txt"))
        self.assertTrue(match_path("v[0-9]", "v7"))
        self.assertFalse(match_path("v[0-9]", "vx"))

    def test_negated_sets(self) -> None:
        for pattern in ("v[!0-9]", "v[^0-9]"):
            with self.subTest(pattern=pattern):
                self.assertTrue(match_path(pattern, "vx"))
                self.assertFalse(match_path(pattern, "v3"))

    def test_leading_close_bracket_and_dash_are_literal(self) -> None:
        self.assertTrue(match_path("[]a]", "]"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[!]]", "x"))
        self.assertFalse(match_path("[!]]", "]"))

    def test_escaped_bracket_members(self) -> None:
        self.assertTrue(match_path(r"[\]]", "]"))
        self.assertTrue(match_path(r"[a\-c]", "-"))
        self.assertFalse(match_path(r"[a\-c]", "b"))

    def test_range_never_matches_slash(self) -> None:
        self.assertFalse(match_path("a[+-0]b", "a/b"))
        self.assertTrue(match_path("a[+-0]b", "a.b"))


class TestRecursive(unittest.TestCase):
    def test_leading_double_star(self) -> None:
        for path in ("b.txt", "a/b.txt", "a/c/b.txt"):
            with self.subTest(path=path):
                self.assertTrue(match_path("**/b.txt", path))
        self.assertFalse(match_path("**/b.txt", "a/xb.txt"))

    def test_middle_double_star_matches_zero_or_more(self) -> None:
        for path in ("a/b", "a/x/b", "a/x/y/b"):
            with self.subTest(path=path):
                self.assertTrue(match_path("a/**/b", path))
        self.assertFalse(match_path("a/**/b", "ab"))
        self.assertFalse(match_path("a/**/b", "a/x/bb"))

    def test_trailing_double_star_requires_a_child(self) -> None:
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertTrue(match_path("src/**", "src/a/b/c"))
        self.assertFalse(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "srcx/a"))

    def test_lone_double_star_matches_everything_visible(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_consecutive_double_stars_collapse(self) -> None:
        self.assertEqual(compile_pattern("a/**/**/b").pattern, compile_pattern("a/**/b").pattern)
        self.assertTrue(match_path("a/**/**/b", "a/b"))


class TestHiddenNames(unittest.TestCase):
    def test_wildcards_skip_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[!a]env", ".env"))
        self.assertTrue(match_path("*env", "dotenv"))
        self.assertTrue(match_path("a*", "a.b"))

    def test_double_star_does_not_enter_hidden_directories(self) -> None:
        self.assertFalse(match_path("**", ".git/config"))
        self.assertFalse(match_path("**/config", ".git/config"))
        self.assertFalse(match_path("src/**", "src/.cache/x"))

    def test_explicit_dot_matches(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))
        self.assertTrue(match_path("**/.gitignore", "pkg/.gitignore"))


class TestRuleSet(unittest.TestCase):
    PATHS = [
        "src/app.py",
        "src/app.pyc",
        "src/util/io.py",
        "src/util/gen_io.py",
        "tests/test_app.py",
        "README.md",
    ]

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!**/*.pyc", "!src/util/gen_*", "src/util/gen_io.py"]
        self.assertEqual(
            filter_paths(rules, self.PATHS),
            ("src/app.py", "src/util/gen_io.py", "src/util/io.py"),
        )

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(["!*.md"], self.PATHS), ())

    def test_negated_then_reincluded_order_matters(self) -> None:
        self.assertEqual(filter_paths(["!*.md", "*.md"], self.PATHS), ("README.md",))
        self.assertEqual(filter_paths(["*.md", "!*.md"], self.PATHS), ())

    def test_escaped_leading_bang_is_literal(self) -> None:
        self.assertEqual(filter_paths([r"\!keep"], ["!keep", "keep"]), ("!keep",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertFalse(GlobRuleSet().selects("a"))

    def test_results_sorted_and_deduplicated(self) -> None:
        paths = ["b", "a-b", "a/b", "a/b", "A"]
        result = filter_paths(["**"], paths)
        self.assertEqual(result, ("A", "a/b", "a-b", "b"))
        self.assertEqual(result, filter_paths(["**"], list(reversed(paths))))

    def test_parse_records_negation(self) -> None:
        ruleset = GlobRuleSet.parse(["*.py", "!test_*"])
        self.assertEqual(ruleset.rules, (GlobRule("*.py"), GlobRule("test_*", negated=True)))
        self.assertTrue(ruleset.selects("app.py"))
        self.assertFalse(ruleset.selects("test_app.py"))

    def test_rule_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule.parse("!*.py").matches("a.py"))

    def test_dataclasses_are_frozen(self) -> None:
        rule = GlobRule("*.py")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRuleSet().rules = ()  # type: ignore[misc]

    def test_path_sort_key(self) -> None:
        self.assertEqual(path_sort_key("a/b/c"), ("a", "b", "c"))


class TestInvalidInput(unittest.TestCase):
    BAD_RELATIVE = [
        "",
        "/abs",
        "a//b",
        "a/",
        "../a",
        "a/../b",
        "a/..",
        "./a",
        "a/./b",
        "a\n",
        "a\x00b",
        "a\tb",
        "a\x7f",
        "a\x85b",
    ]

    def test_invalid_paths(self) -> None:
        for path in self.BAD_RELATIVE:
            with self.subTest(path=path):
                with self.assertRaises(PathGlobError):
                    validate_path(path)
                with self.assertRaises(PathGlobError):
                    match_path("**", path)
                with self.assertRaises(PathGlobError):
                    filter_paths(["**"], ["ok", path])

    def test_invalid_patterns(self) -> None:
        for pattern in self.BAD_RELATIVE:
            with self.subTest(pattern=pattern):
                with self.assertRaises(PathGlobError):
                    compile_pattern(pattern)
                with self.assertRaises(PathGlobError):
                    GlobRule.parse("!" + pattern)

    def test_malformed_glob_syntax(self) -> None:
        for pattern in ("a[bc", "[]", "[!]", "a\\", "[a\\", "[a-\\", "[z-a]", "a**", "**b/c", "[[:alpha:]]"):
            with self.subTest(pattern=pattern):
                with self.assertRaises(PathGlobError):
                    compile_pattern(pattern)

    def test_non_string_values(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value):
                with self.assertRaises(PathGlobError):
                    validate_path(value)
                with self.assertRaises(PathGlobError):
                    GlobRule.parse(value)
                with self.assertRaises(PathGlobError):
                    GlobRule(value)  # type: ignore[arg-type]

    def test_bare_negation(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule.parse("!")

    def test_single_string_instead_of_iterable(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths("*.py", ["a.py"])
        with self.assertRaises(PathGlobError):
            filter_paths(["*.py"], "a.py")

    def test_malformed_rule_records(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("*.py", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRuleSet(["*.py"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRuleSet(("*.py",))  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            filter_paths(["*.py", None], ["a.py"])  # type: ignore[list-item]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
