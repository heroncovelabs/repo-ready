import dataclasses
import unittest

from repo_ready.d30b_path_glob_082 import (
    GlobError,
    GlobRule,
    match_path,
    parse_rule,
    path_sort_key,
    select_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))
        self.assertFalse(match_path("src", "src/a.py"))

    def test_star_and_question_stay_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/.py.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_path("?.txt", "a.txt"))
        self.assertFalse(match_path("?.txt", "ab.txt"))
        self.assertTrue(match_path("*", "a"))
        self.assertFalse(match_path("*", "a/b"))

    def test_bracket_expressions(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileA.txt"))
        self.assertTrue(match_path("file[!0-9].txt", "fileA.txt"))
        self.assertFalse(match_path("file[!0-9].txt", "file7.txt"))
        self.assertTrue(match_path("[]a]", "]"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[\\]]", "]"))
        self.assertTrue(match_path("[^]", "^"))

    def test_escapes(self) -> None:
        self.assertTrue(match_path("a\\*b", "a*b"))
        self.assertFalse(match_path("a\\*b", "axb"))
        self.assertTrue(match_path("\\!x", "!x"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(c).{d}", "a+b(c).{d}"))
        self.assertFalse(match_path("a.b", "axb"))

    def test_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "x/y/a.py"))
        self.assertTrue(match_path("src/**", "src"))
        self.assertTrue(match_path("src/**", "src/x/y"))
        self.assertTrue(match_path("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertFalse(match_path("src/**/test_*.py", "lib/test_a.py"))
        self.assertTrue(match_path("**/**/a", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_hidden_segments_need_explicit_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertFalse(match_path("**/a", ".git/a"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".git/**", ".git/config"))
        self.assertTrue(match_path("a*", "a.b"))

    def test_negated_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("!a", "a")


class TestParseRule(unittest.TestCase):
    def test_negation(self) -> None:
        rule = parse_rule("!build/**")
        self.assertEqual((rule.pattern, rule.negated), ("build/**", True))
        self.assertTrue(rule.matches("build/x"))
        self.assertFalse(parse_rule("build").negated)

    def test_rule_is_frozen_and_comparable(self) -> None:
        rule = parse_rule("a/*")
        self.assertIsInstance(rule, GlobRule)
        self.assertEqual(rule, parse_rule("a/*"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_malformed_patterns(self) -> None:
        bad = [
            "",
            "!",
            "/abs",
            "!/abs",
            "a//b",
            "a/",
            "../a",
            "a/../b",
            "./a",
            "a/.",
            "\\.\\.",
            "!..",
            "a**",
            "**b/c",
            "a/***",
            "[abc",
            "[]",
            "[!]",
            "a[b/c]",
            "[z-a]",
            "trailing\\",
            "[a\\",
            "a\nb",
            "a\n",
            "a\x00b",
            "a\x7f",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                parse_rule(pattern)

    def test_non_string_rule(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_rule(value)

    def test_dot_prefixed_globs_are_not_traversal(self) -> None:
        self.assertTrue(parse_rule("..*").matches("..x"))
        self.assertTrue(parse_rule("...").matches("..."))


class TestValidatePath(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(validate_path("a/b c/.d"), "a/b c/.d")

    def test_invalid(self) -> None:
        for path in ("", "/a", "a//b", "a/", "..", "a/../b", "./a", "a/.", "a\n", "a\tb"):
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(3)

    def test_matching_rejects_bad_paths(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "../etc/passwd")


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/gen/x.py", "docs/index.md", "src/a-b.py", "src/a/c.py"]

    def test_positive_rules(self) -> None:
        self.assertEqual(select_paths(["src/*.py"], self.PATHS), ("src/a-b.py", "src/a.py", "src/b.py"))

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**/*.py", "!src/gen/**", "src/gen/x.py"]
        self.assertEqual(
            select_paths(rules, self.PATHS),
            ("src/a/c.py", "src/a-b.py", "src/a.py", "src/b.py", "src/gen/x.py"),
        )
        self.assertEqual(
            select_paths(["src/**/*.py", "!src/gen/**"], self.PATHS),
            ("src/a/c.py", "src/a-b.py", "src/a.py", "src/b.py"),
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())

    def test_sorted_segment_wise_and_deduplicated(self) -> None:
        paths = ["b", "a-b", "a/b", "a/b", "A"]
        self.assertEqual(select_paths(["**"], paths), ("A", "a/b", "a-b", "b"))
        self.assertEqual(select_paths(["**"], reversed(paths)), select_paths(["**"], paths))
        self.assertLess(path_sort_key("a/b"), path_sort_key("a-b"))

    def test_accepts_generators(self) -> None:
        self.assertEqual(select_paths((r for r in ["*.md"]), iter(["x.md", "y.txt"])), ("x.md",))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("**", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], ["a", 1])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["**", "[bad"], ["a"])
        with self.assertRaises(GlobError):
            select_paths(["**"], ["a", "../b"])


if __name__ == "__main__":
    unittest.main()
