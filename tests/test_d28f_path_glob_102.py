import dataclasses
import unittest

from repo_ready.d28f_path_glob_102 import (
    GlobError,
    GlobRule,
    compile_rules,
    filter_paths,
    is_included,
    match_path,
    normalize_path,
    parse_rule,
)


class TestNormalizePath(unittest.TestCase):
    def test_drops_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("a/"), "a")

    def test_rejects_invalid_paths(self) -> None:
        cases = ["", ".", "./", "/etc/passwd", "a/../b", "..", "a\\b", "a\x00b"]
        for path in cases:
            with self.subTest(path=path), self.assertRaises(GlobError):
                normalize_path(path)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 3, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(GlobError):
                normalize_path(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../x")


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py", "./src/a.py"], ["src/b.py", "src", "src/a.py/x"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/x.py"], ["src/pkg/a.py", "a.py"])
        self.assert_matches("*", ["a", "b.txt"], ["a/b"])

    def test_question_mark_and_brackets(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file10.txt"])
        self.assert_matches("v[0-9].md", ["v1.md"], ["vx.md", "v10.md"])
        self.assert_matches("v[!0-9].md", ["vx.md"], ["v1.md"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assert_matches(
            "src/**/*.py",
            ["src/a.py", "src/pkg/a.py", "src/pkg/sub/a.py"],
            ["a.py", "src/a.txt", "lib/src/a.py"],
        )
        self.assert_matches("**", ["a", "a/b/c"], [])
        self.assert_matches("docs/**", ["docs", "docs/a", "docs/x/y"], ["doc", "other/a"])
        self.assert_matches("**/test_*.py", ["test_a.py", "x/y/test_a.py"], ["x/a_test.py"])

    def test_consecutive_double_stars(self) -> None:
        self.assert_matches("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a", "b"])

    def test_leading_dot_requires_explicit_match(self) -> None:
        self.assert_matches("*", ["visible"], [".hidden"])
        self.assert_matches("?env", [], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches("**/*.py", ["a/b.py"], [".git/b.py", "a/.cache/b.py"])
        self.assert_matches(".git/**", [".git/config"], [])

    def test_case_sensitive(self) -> None:
        self.assert_matches("*.PY", ["A.PY"], ["a.py"])

    def test_rejects_negated_pattern(self) -> None:
        with self.assertRaises(GlobError):
            match_path("!*.py", "a.py")

    def test_rejects_invalid_patterns(self) -> None:
        cases = ["", "/abs/*.py", "a//b", "./a", "a/./b", "../a", "a/..", "a**", "**b/c", "a\\b", "a\x00"]
        for pattern in cases:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                match_path(pattern, "a")

    def test_rejects_traversal_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "src/../../etc/passwd")


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", negated=False))
        self.assertEqual(parse_rule("!src/*.py"), GlobRule("src/*.py", negated=True))
        self.assertEqual(GlobRule("a/**/b").segments, ("a", "**", "b"))

    def test_parse_rule_rejects_bad_input(self) -> None:
        for value in ("!", "!/a", "!../a", 7, None):
            with self.subTest(value=value), self.assertRaises(GlobError):
                parse_rule(value)  # type: ignore[arg-type]

    def test_rule_validates_negated_flag(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_rule_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("a").pattern = "b"  # type: ignore[misc]

    def test_compile_rules_preserves_order(self) -> None:
        self.assertEqual(
            compile_rules(["b/*", "!a", "a"]),
            (GlobRule("b/*"), GlobRule("a", True), GlobRule("a")),
        )
        self.assertEqual(compile_rules([]), ())

    def test_compile_rules_rejects_non_iterables(self) -> None:
        for value in ("src/*.py", b"x", 5, None):
            with self.subTest(value=value), self.assertRaises(GlobError):
                compile_rules(value)  # type: ignore[arg-type]

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**/*.py", "!src/**/test_*.py", "src/keep/test_me.py"]
        self.assertTrue(is_included(rules, "src/a.py"))
        self.assertFalse(is_included(rules, "src/pkg/test_a.py"))
        self.assertTrue(is_included(rules, "src/keep/test_me.py"))
        self.assertFalse(is_included(rules, "README.md"))

    def test_accepts_compiled_rules(self) -> None:
        rules = compile_rules(["*.md", "!CHANGELOG.md"])
        self.assertTrue(is_included(rules, "README.md"))
        self.assertFalse(is_included(rules, "CHANGELOG.md"))

    def test_empty_and_negation_only_rules_include_nothing(self) -> None:
        self.assertFalse(is_included([], "a.py"))
        self.assertFalse(is_included(["!a.py"], "a.py"))

    def test_rejects_malformed_rule_entries(self) -> None:
        for rules in (["*.py", 3], ["*.py", None], ["../*"], "*.py"):
            with self.subTest(rules=rules), self.assertRaises(GlobError):
                is_included(rules, "a.py")  # type: ignore[arg-type]


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "src/a.py",
        "./src/a.py",
        "src/pkg/test_b.py",
        "docs/index.md",
        "src-old/a.py",
        "src/.cache/c.py",
    ]

    def test_filters_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py", "!**/test_*.py"], self.PATHS),
            ("src/a.py", "src/pkg/b.py", "src-old/a.py"),
        )

    def test_sorted_by_segments(self) -> None:
        self.assertEqual(filter_paths(["**"], ["a-b", "a/b", "a.c", "A"]), ("A", "a/b", "a-b", "a.c"))

    def test_order_independent_and_deduplicated(self) -> None:
        rules = ["src/**"]
        first = filter_paths(rules, self.PATHS)
        self.assertEqual(first, filter_paths(rules, list(reversed(self.PATHS))))
        self.assertEqual(first, ("src/a.py", "src/pkg/b.py", "src/pkg/test_b.py"))

    def test_accepts_generators(self) -> None:
        paths = (path for path in ["b.txt", "a.txt"])
        self.assertEqual(filter_paths(iter(["*.txt"]), paths), ("a.txt", "b.txt"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())

    def test_rejects_malformed_paths(self) -> None:
        for paths in (["a.py", "../b.py"], ["a.py", None], ["/abs"], "a.py", 3):
            with self.subTest(paths=paths), self.assertRaises(GlobError):
                filter_paths(["**"], paths)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
