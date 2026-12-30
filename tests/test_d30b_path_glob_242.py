import dataclasses
import unittest

from repo_ready.d30b_path_glob_242 import (
    GlobError,
    GlobRule,
    compile_pattern,
    match_path,
    parse_rule,
    select_paths,
    sort_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in non_matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src", "a.py", "src/a.py/x"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("*.py", ["a.py", "py.py", "x.y.py"], ["dir/a.py", "a.pyc"])
        self.assert_matches("src/*", ["src/a", "src/b.txt"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("?.txt", ["a.txt", "1.txt"], ["ab.txt", ".txt", "a.txt.bak"])

    def test_bracket_expressions(self) -> None:
        self.assert_matches("[abc].md", ["a.md", "c.md"], ["d.md", "ab.md"])
        self.assert_matches("v[0-9]", ["v0", "v9"], ["va", "v10"])
        self.assert_matches("v[!0-9]", ["va"], ["v1", "v"])
        self.assert_matches("x[]]", ["x]"], ["x["])
        self.assert_matches("x[!]]", ["xa"], ["x]"])
        self.assert_matches("x[a-]", ["xa", "x-"], ["xb"])
        self.assert_matches("x[\\]a]", ["x]", "xa"], ["xb"])

    def test_escapes(self) -> None:
        self.assert_matches("a\\*b", ["a*b"], ["axb"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).{d}$", ["a+b(c).{d}$"], ["aab(c)x{d}"])

    def test_double_star(self) -> None:
        self.assert_matches("**/*.py", ["a.py", "x/a.py", "x/y/z/a.py"], ["a.txt", "x/a.pyc"])
        self.assert_matches("src/**", ["src", "src/a", "src/a/b/c"], ["lib/a", "srcx"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/x/c", "b", "a/b/c"])
        self.assert_matches("**", ["a", "a/b/c"], [])
        self.assert_matches("**/**/a", ["a", "x/a", "x/y/a"], ["x/b"])

    def test_leading_dot_needs_literal_match(self) -> None:
        self.assert_matches("*", ["a"], [".hidden"])
        self.assert_matches("?git", [], [".git"])
        self.assert_matches("[.]git", [], [".git"])
        self.assert_matches(".*", [".git", ".a"], ["a"])
        self.assert_matches("**/*.py", ["a/b.py"], [".venv/b.py", "a/.b.py"])
        self.assert_matches(".venv/**/*.py", [".venv/b.py", ".venv/x/b.py"], [])
        self.assert_matches("\\.env", [".env"], ["xenv"])
        self.assert_matches("a.*", ["a.b", "a."], [])

    def test_deep_double_star_is_fast(self) -> None:
        path = "/".join(["d"] * 40) + "/end"
        self.assertTrue(match_path("**/**/**/**/**/end", path))
        self.assertFalse(match_path("**/**/**/**/**/missing", path))


class TestCompilePattern(unittest.TestCase):
    def test_pattern_is_frozen_and_reusable(self) -> None:
        pattern = compile_pattern("src/**/*.py")
        self.assertEqual(pattern.pattern, "src/**/*.py")
        self.assertTrue(pattern.matches("src/a/b.py"))
        self.assertFalse(pattern.matches("lib/b.py"))
        self.assertEqual(pattern, compile_pattern("src/**/*.py"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.pattern = "x"  # type: ignore[misc]

    def test_malformed_patterns(self) -> None:
        cases = {
            "": "must not be empty",
            "/abs": "must be relative",
            "a//b": "empty segment",
            "a/": "empty segment",
            "../a": "traversal",
            "a/../b": "traversal",
            "./a": "traversal",
            "a/..": "traversal",
            "a**": "whole path segment",
            "**b/c": "whole path segment",
            "a/***": "whole path segment",
            "[abc": "unterminated",
            "[]": "unterminated",
            "[!]": "unterminated",
            "a\\": "dangling escape",
            "[a\\": "dangling escape",
            "[a-\\": "dangling escape",
            "[z-a]": "reversed range",
            "a\nb": "control character",
            "a\n": "control character",
            "a\x00": "control character",
            "a\tb": "control character",
            "a\x7f": "control character",
        }
        for pattern, message in cases.items():
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(GlobError, message):
                    compile_pattern(pattern)

    def test_non_string_pattern(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(GlobError, "must be a string"):
                    compile_pattern(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestValidatePath(unittest.TestCase):
    def test_valid_paths_unchanged(self) -> None:
        for path in ("a", "a/b.txt", ".hidden/x", "a b/c-d_e", "...", "..a"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_invalid_paths(self) -> None:
        cases = {
            "": "must not be empty",
            "/etc/passwd": "must be relative",
            "a//b": "empty segment",
            "a/": "empty segment",
            "..": "traversal",
            "../secret": "traversal",
            "a/../../b": "traversal",
            ".": "traversal",
            "a/./b": "traversal",
            "..\\secret": "separator",
            "a\\b": "separator",
            "a\n": "control character",
            "a\rb": "control character",
            "a\x00b": "control character",
        }
        for path, message in cases.items():
            with self.subTest(path=path):
                with self.assertRaisesRegex(GlobError, message):
                    validate_path(path)

    def test_match_rejects_invalid_path(self) -> None:
        with self.assertRaisesRegex(GlobError, "traversal"):
            match_path("**", "a/../b")
        with self.assertRaisesRegex(GlobError, "must be a string"):
            match_path("*", None)  # type: ignore[arg-type]


class TestParseRule(unittest.TestCase):
    def test_include_and_negated_rules(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule(compile_pattern("*.py"), negated=False))
        rule = parse_rule("!tests/**")
        self.assertTrue(rule.negated)
        self.assertEqual(rule.pattern.pattern, "tests/**")

    def test_only_first_bang_negates(self) -> None:
        rule = parse_rule("!!a")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.pattern.matches("!a"))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule("\\!a")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.pattern.matches("!a"))

    def test_invalid_rules(self) -> None:
        with self.assertRaisesRegex(GlobError, "must not be empty"):
            parse_rule("!")
        with self.assertRaisesRegex(GlobError, "must not be empty"):
            parse_rule("")
        with self.assertRaisesRegex(GlobError, "traversal"):
            parse_rule("!../x")
        with self.assertRaisesRegex(GlobError, "rule must be a string"):
            parse_rule(3)


class TestSortPaths(unittest.TestCase):
    def test_sorted_by_segments_and_deduplicated(self) -> None:
        paths = ["b", "a/b", "a-b", "a/a", "a/b", "A"]
        self.assertEqual(sort_paths(paths), ("A", "a/a", "a/b", "a-b", "b"))

    def test_order_independent(self) -> None:
        paths = ["z/1", "y", "z", "x/y/z"]
        self.assertEqual(sort_paths(paths), sort_paths(reversed(paths)))

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_invalid(self) -> None:
        with self.assertRaisesRegex(GlobError, "iterable of strings"):
            sort_paths("abc")
        with self.assertRaisesRegex(GlobError, "iterable of strings"):
            sort_paths(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(GlobError, "traversal"):
            sort_paths(["ok", "../bad"])
        with self.assertRaisesRegex(GlobError, "must be a string"):
            sort_paths(["ok", 1])  # type: ignore[list-item]


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "tests/test_a.py",
        "src/pkg/_gen.py",
        ".venv/lib/x.py",
        "docs/index.md",
    ]

    def test_include_only(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py"]),
            ("src/pkg/_gen.py", "src/pkg/a.py", "src/pkg/b.py", "tests/test_a.py"),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py", "!tests/**", "!**/_*.py"]),
            ("src/pkg/a.py", "src/pkg/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/pkg/*.py", "src/pkg/a.py"]
        self.assertEqual(select_paths(self.PATHS, rules), ("src/pkg/a.py",))

    def test_leading_negation_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!**"]), ())

    def test_multiple_includes(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["*.md", "docs/*"]),
            ("README.md", "docs/index.md"),
        )

    def test_explicit_hidden_include(self) -> None:
        self.assertEqual(select_paths(self.PATHS, [".venv/**"]), (".venv/lib/x.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(self.PATHS, []), ())

    def test_deterministic_and_deduplicated(self) -> None:
        first = select_paths(self.PATHS + self.PATHS, ["**"])
        self.assertEqual(first, select_paths(list(reversed(self.PATHS)), ["**"]))
        self.assertEqual(len(first), len(set(first)))
        self.assertEqual(first, sort_paths(first))

    def test_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(GlobError, "rules must be an iterable"):
            select_paths(self.PATHS, "**")
        with self.assertRaisesRegex(GlobError, "paths must be an iterable"):
            select_paths("README.md", ["**"])
        with self.assertRaisesRegex(GlobError, "traversal"):
            select_paths(["a", "../etc/passwd"], ["**"])
        with self.assertRaisesRegex(GlobError, "unterminated"):
            select_paths(self.PATHS, ["**", "!["])
        with self.assertRaisesRegex(GlobError, "rule must be a string"):
            select_paths(self.PATHS, [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
