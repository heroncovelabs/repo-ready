import dataclasses
import unittest

from repo_ready.d30b_path_glob_162 import (
    GlobError,
    GlobRule,
    compile_pattern,
    filter_paths,
    match_path,
    parse_rule,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src/b.py", "a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/x.y.py"], ["src/pkg/a.py", "a.py"])
        self.assert_matches("*", ["a", "a.txt"], ["a/b"])
        self.assert_matches("a*b", ["ab", "axxb"], ["a/b", "axxbc"])

    def test_question_mark(self) -> None:
        self.assert_matches("?.txt", ["a.txt"], ["ab.txt", ".txt", "x/a.txt"])
        self.assert_matches("a?c", ["abc"], ["ac", "a/c"])

    def test_bracket_expressions(self) -> None:
        self.assert_matches("[abc].py", ["a.py", "c.py"], ["d.py", "ab.py"])
        self.assert_matches("[a-c]", ["a", "b", "c"], ["d", "A"])
        self.assert_matches("[!a-c]", ["d", "Z"], ["a", "c"])
        self.assert_matches("[]]", ["]"], ["a"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches("[-a]", ["a", "-"], ["b"])

    def test_negated_bracket_never_matches_slash(self) -> None:
        self.assertFalse(match_path("a[!x]b", "a/b"))

    def test_escapes(self) -> None:
        self.assert_matches(r"\*.txt", ["*.txt"], ["a.txt"])
        self.assert_matches(r"a\?", ["a?"], ["ab"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).txt", ["a+b(c).txt"], ["aab(c)xtxt"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assert_matches(
            "src/**/test_*.py",
            ["src/test_a.py", "src/x/test_a.py", "src/x/y/test_a.py"],
            ["test_a.py", "src/x/a.py", "lib/test_a.py"],
        )
        self.assert_matches("**/*.md", ["README.md", "docs/a/b.md"], ["docs/a.txt"])

    def test_trailing_double_star_matches_contents_only(self) -> None:
        self.assert_matches("src/**", ["src/a", "src/a/b/c"], ["src", "lib/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])

    def test_hidden_names_need_literal_dot(self) -> None:
        self.assert_matches("*", ["a"], [".git"])
        self.assert_matches("?git", [], [".git"])
        self.assert_matches("[.]git", [], [".git"])
        self.assert_matches(".*", [".git", ".env"], ["git"])
        self.assert_matches("**/*.py", ["a/b.py"], [".venv/b.py", "a/.b.py"])
        self.assert_matches("**", ["a/b"], [".git/config", "a/.hidden"])
        self.assert_matches(".git/**", [".git/config"], [])
        self.assert_matches("a*", ["a.b"], [])


class TestPatternValidation(unittest.TestCase):
    def test_rejects_malformed_patterns(self) -> None:
        bad_patterns = [
            "",
            "/abs",
            "a//b",
            "a/",
            "../x",
            "a/../b",
            "a/./b",
            ".",
            "..",
            "a**",
            "**b",
            "a/***/b",
            "**/**",
            "a/**/**/b",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "[+-0]",
            "[!+-0]",
            "[[:alpha:]]",
            "a\\",
            "a\nb",
            "a\n",
            "a\x00b",
            "a\tb",
            "a\x7f",
            "a\x85",
        ]
        for pattern in bad_patterns:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_rejects_non_string_pattern(self) -> None:
        for pattern in (None, 1, b"a", ["a"]):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compile_pattern("")


class TestPathValidation(unittest.TestCase):
    def test_accepts_valid_paths(self) -> None:
        for path in ("a", "a/b.txt", ".git/config", "a b/c", "a..b"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_traversal_and_malformed_paths(self) -> None:
        bad_paths = ["", "/etc/passwd", "../x", "a/../../b", "a/..", "./a", "a/.", "a//b", "a/", "a\n", "a\x00", "a\x9f"]
        for path in bad_paths:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)
            with self.subTest(path=path, via="match"), self.assertRaises(GlobError):
                match_path("**", path)

    def test_rejects_non_string_path(self) -> None:
        for path in (None, 3, b"a"):
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)  # type: ignore[arg-type]


class TestRules(unittest.TestCase):
    def test_parse_positive_and_negated(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_leading_bang_is_literal(self) -> None:
        rule = parse_rule(r"\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))

    def test_rejects_invalid_rules(self) -> None:
        for text in ("", "!", "!/abs", "!../x", None, 5):
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)  # type: ignore[arg-type]

    def test_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "src/pkg/gen/c.py",
        "src/pkg-extra/d.py",
        "tests/test_a.py",
    ]

    def test_selects_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py"], self.PATHS),
            ("src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py", "src/pkg-extra/d.py", "tests/test_a.py"),
        )

    def test_negation_excludes_later_matches(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/pkg/gen/**"], self.PATHS),
            ("src/pkg/a.py", "src/pkg/b.py", "src/pkg-extra/d.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!src/**", "src/pkg/a.py"]
        self.assertEqual(filter_paths(rules, self.PATHS), ("src/pkg/a.py", "tests/test_a.py"))

    def test_accepts_rule_objects(self) -> None:
        rules = [GlobRule("*.md"), GlobRule("README.md", negated=True)]
        self.assertEqual(filter_paths(rules, self.PATHS), ())

    def test_deduplicates_and_is_order_independent(self) -> None:
        paths = ["b", "a", "b", "a/z", "a-b"]
        expected = ("a", "a/z", "a-b", "b")
        self.assertEqual(filter_paths(["**"], paths), expected)
        self.assertEqual(filter_paths(["**"], tuple(reversed(paths))), expected)

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths(["!**"], self.PATHS), ())

    def test_rejects_invalid_collections(self) -> None:
        for rules, paths in (("**", ["a"]), (["**"], "a"), (None, ["a"]), (["**"], {"a"})):
            with self.subTest(rules=rules, paths=paths), self.assertRaises(GlobError):
                filter_paths(rules, paths)  # type: ignore[arg-type]

    def test_rejects_malformed_entries(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(["**"], ["ok", "../escape"])
        with self.assertRaises(GlobError):
            filter_paths([], ["../escape"])
        with self.assertRaises(GlobError):
            filter_paths(["ok", 3], ["ok"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
