import dataclasses
import unittest

from repo_ready.d28f_path_glob_162 import (
    GlobError,
    GlobRule,
    filter_paths,
    match_path,
    normalize_path,
    normalize_pattern,
    parse_rule,
    sort_paths,
)


class TestNormalize(unittest.TestCase):
    def test_drops_empty_and_dot_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py/"), "src/pkg/a.py")

    def test_pattern_keeps_wildcards(self) -> None:
        self.assertEqual(normalize_pattern("src/**/./*.py"), "src/**/*.py")

    def test_invalid_paths(self) -> None:
        cases = {
            "": "non-empty",
            ".": "non-empty",
            "//": "repository-relative",
            "/etc/passwd": "repository-relative",
            "../secret": "traverse",
            "a/../../b": "traverse",
            "a\\b": "separators",
            "a\x00b": "NUL",
        }
        for path, message in cases.items():
            with self.subTest(path=path):
                with self.assertRaisesRegex(GlobError, message):
                    normalize_path(path)

    def test_non_string_path(self) -> None:
        with self.assertRaisesRegex(GlobError, "path must be a string, got int"):
            normalize_path(3)  # type: ignore[arg-type]

    def test_invalid_patterns(self) -> None:
        cases = {
            "a**/b": "whole path segment",
            "src/**.py": "whole path segment",
            "src/[ab": "unterminated",
            "[!]": "unterminated",
            "../*.py": "traverse",
        }
        for pattern, message in cases.items():
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(GlobError, message):
                    normalize_pattern(pattern)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py", "./src//a.py"], ["src/a.pyc", "src", "a.py"])

    def test_star_does_not_cross_separator(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/.py"], ["src/pkg/a.py", "a.py"])

    def test_question_mark_and_brackets(self) -> None:
        self.assert_matches("f?.[ch]", ["f1.c", "fx.h"], ["f.c", "f12.c", "f1.o"])
        self.assert_matches("v[0-9]", ["v0", "v9"], ["va", "v10"])
        self.assert_matches("[!a]x", ["bx"], ["ax"])
        self.assert_matches("[]]", ["]"], ["a"])

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assert_matches(
            "src/**/*.py",
            ["src/a.py", "src/pkg/a.py", "src/pkg/sub/a.py"],
            ["a.py", "src/pkg/a.txt", "lib/src/a.py"],
        )

    def test_leading_and_trailing_recursive(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "x/y/test_b.py"], ["x/a_test.py"])
        self.assert_matches("docs/**", ["docs/a", "docs/x/y.md"], ["doc/a", "src/docs/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])

    def test_consecutive_recursive_segments(self) -> None:
        self.assert_matches("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/x"])

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("*.PY", "a.py"))

    def test_rejects_traversal_in_path(self) -> None:
        with self.assertRaisesRegex(GlobError, "traverse"):
            match_path("**", "src/../../etc")


class TestRules(unittest.TestCase):
    def test_parse_plain_and_negated(self) -> None:
        self.assertEqual(parse_rule(" src/*.py "), GlobRule("src/*.py", False))
        self.assertEqual(parse_rule("!./src//*.py"), GlobRule("src/*.py", True))

    def test_rule_is_normalized_and_frozen(self) -> None:
        rule = GlobRule("./a//b")
        self.assertEqual(rule.pattern, "a/b")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_negation_ignored_by_matches(self) -> None:
        self.assertTrue(parse_rule("!*.py").matches("a.py"))

    def test_invalid_rules(self) -> None:
        with self.assertRaisesRegex(GlobError, "non-empty"):
            parse_rule("!")
        with self.assertRaisesRegex(GlobError, "non-empty"):
            parse_rule("   ")
        with self.assertRaisesRegex(GlobError, "rule must be a string, got NoneType"):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(GlobError, "negated must be a bool"):
            GlobRule("a", negated=1)  # type: ignore[arg-type]


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "src/pkg/a.py",
        "src/a.py",
        "src/pkg/gen/c.py",
        "docs/index.md",
        "README.md",
    ]

    def test_selects_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["src/**/*.py"]),
            ("src/a.py", "src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!src/pkg/gen/**", "src/pkg/gen/c.py"]
        self.assertEqual(
            filter_paths(self.PATHS, rules),
            ("src/a.py", "src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py"),
        )
        self.assertEqual(
            filter_paths(self.PATHS, rules[:2]),
            ("src/a.py", "src/pkg/a.py", "src/pkg/b.py"),
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["!**/*.md"]), ())

    def test_accepts_rule_objects_and_generators(self) -> None:
        rules = (rule for rule in [GlobRule("*.md"), GlobRule("README.md", negated=True)])
        self.assertEqual(filter_paths(iter(self.PATHS), rules), ())
        self.assertEqual(filter_paths(self.PATHS, [GlobRule("*.md")]), ("README.md",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_deduplicates_normalized_paths(self) -> None:
        paths = ["a/b", "./a/b", "a//b/", "a/b"]
        self.assertEqual(filter_paths(paths, ["**"]), ("a/b",))

    def test_independent_of_input_order(self) -> None:
        expected = filter_paths(self.PATHS, ["**", "!docs/**"])
        self.assertEqual(filter_paths(list(reversed(self.PATHS)), ["**", "!docs/**"]), expected)
        self.assertEqual(
            expected,
            ("README.md", "src/a.py", "src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py"),
        )

    def test_rejects_malformed_inputs(self) -> None:
        cases = [
            ("src/a.py", ["**"], "not a string"),
            (self.PATHS, "**", "not a string"),
            (None, ["**"], "iterable of strings"),
            (self.PATHS, 5, "iterable of rules"),
            (["a", 1], ["**"], "got int"),
            (["a", "../b"], ["**"], "traverse"),
            (["a"], ["**", "/abs"], "repository-relative"),
            (["a"], ["[x"], "unterminated"),
        ]
        for paths, rules, message in cases:
            with self.subTest(paths=paths, rules=rules):
                with self.assertRaisesRegex(GlobError, message):
                    filter_paths(paths, rules)  # type: ignore[arg-type]


class TestSortPaths(unittest.TestCase):
    def test_segment_order(self) -> None:
        self.assertEqual(
            sort_paths(["a.txt", "a-b", "a/b", "a/a", "B"]),
            ("B", "a/a", "a/b", "a-b", "a.txt"),
        )

    def test_empty_and_duplicates(self) -> None:
        self.assertEqual(sort_paths([]), ())
        self.assertEqual(sort_paths(["x", "./x"]), ("x",))


if __name__ == "__main__":
    unittest.main()
