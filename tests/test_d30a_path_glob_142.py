import dataclasses
import unittest

from repo_ready.d30a_path_glob_142 import (
    GlobError,
    GlobRule,
    filter_paths,
    match_path,
    parse_rule,
    parse_rules,
    validate_path,
)


class TestWildcards(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        rule = parse_rule(pattern)
        for path in matching:
            self.assertTrue(rule.matches(path), f"{pattern!r} should match {path!r}")
        for path in other:
            self.assertFalse(rule.matches(path), f"{pattern!r} should not match {path!r}")

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "a.py", "src/a.py/x"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b.py"], ["src/x/a.py", "a.py"])
        self.assert_matches("*", ["a", "abc"], ["a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("a?c", ["abc", "a-c"], ["ac", "abbc", "a/c"])

    def test_character_classes(self) -> None:
        self.assert_matches("[abc].txt", ["a.txt", "c.txt"], ["d.txt", "ab.txt"])
        self.assert_matches("[a-c]1", ["b1"], ["d1"])
        self.assert_matches("[!a-c]1", ["d1", "Z1"], ["a1"])
        self.assert_matches("[^a]", ["b"], ["a"])
        self.assert_matches("[]x]", ["]", "x"], ["y"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches("[\\]]", ["]"], ["\\"])

    def test_escapes(self) -> None:
        self.assert_matches("a\\*b", ["a*b"], ["axb"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])
        self.assert_matches("a\\?", ["a?"], ["ab"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).{1}", ["a+b(c).{1}"], ["aab(c).{1}"])

    def test_leading_dot_needs_literal_dot(self) -> None:
        self.assert_matches("*", ["a"], [".hidden"])
        self.assert_matches("?bashrc", [], [".bashrc"])
        self.assert_matches("[.]x", [], [".x"])
        self.assert_matches(".*", [".hidden"], ["visible"])
        self.assert_matches("\\.env", [".env"], ["env"])
        self.assert_matches("a/*", ["a/b"], ["a/.git"])


class TestRecursive(unittest.TestCase):
    def test_double_star_matches_zero_or_more_segments(self) -> None:
        rule = parse_rule("src/**/*.py")
        for path in ("src/a.py", "src/x/a.py", "src/x/y/z/a.py"):
            self.assertTrue(rule.matches(path), path)
        for path in ("a.py", "src/a.txt", "lib/src/a.py"):
            self.assertFalse(rule.matches(path), path)

    def test_leading_and_trailing_double_star(self) -> None:
        self.assertTrue(parse_rule("**/a.py").matches("a.py"))
        self.assertTrue(parse_rule("**/a.py").matches("x/y/a.py"))
        self.assertTrue(parse_rule("docs/**").matches("docs"))
        self.assertTrue(parse_rule("docs/**").matches("docs/a/b"))
        self.assertTrue(parse_rule("**").matches("any/depth/file"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(parse_rule("**/**/a").matches("a"))
        self.assertTrue(parse_rule("**/**/a").matches("x/y/a"))

    def test_double_star_skips_dot_segments(self) -> None:
        self.assertFalse(parse_rule("**/a.py").matches(".git/a.py"))
        self.assertTrue(parse_rule("**/.git/*").matches("x/.git/config"))

    def test_deep_path(self) -> None:
        path = "/".join(["d"] * 2000) + "/f.py"
        self.assertTrue(parse_rule("**/f.py").matches(path))
        self.assertFalse(parse_rule("**/g.py").matches(path))


class TestRules(unittest.TestCase):
    def test_parse_rule_fields(self) -> None:
        rule = parse_rule("!build/**")
        self.assertEqual((rule.pattern, rule.negated), ("build/**", True))
        self.assertEqual(parse_rule("a"), GlobRule("a", False, ()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = False  # type: ignore[misc]

    def test_negated_rule_matches_its_pattern(self) -> None:
        self.assertTrue(parse_rule("!*.log").matches("x.log"))

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!tests/**", "tests/keep.py"]
        self.assertTrue(match_path(rules, "src/a.py"))
        self.assertFalse(match_path(rules, "tests/a.py"))
        self.assertTrue(match_path(rules, "tests/keep.py"))
        self.assertFalse(match_path(rules, "README.md"))

    def test_only_negations_select_nothing(self) -> None:
        self.assertFalse(match_path(["!*"], "a"))

    def test_empty_rules_select_nothing(self) -> None:
        self.assertFalse(match_path([], "a"))
        self.assertEqual(parse_rules(()), ())

    def test_literal_bang_inside_pattern(self) -> None:
        self.assertTrue(match_path(["a!b"], "a!b"))
        self.assertTrue(match_path(["\\!x"], "!x"))
        self.assertFalse(match_path(["!!x"], "!x"))


class TestFilterPaths(unittest.TestCase):
    def test_selects_sorts_and_dedupes(self) -> None:
        paths = ["b.py", "a/z.py", "a.py", "a/b/c.py", "b.py", "a-b.py", "notes.txt"]
        self.assertEqual(
            filter_paths(["**/*.py"], paths),
            ("a/b/c.py", "a/z.py", "a-b.py", "a.py", "b.py"),
        )

    def test_order_independent(self) -> None:
        paths = ["c/x", "a/x", "b/x", "a/y"]
        expected = filter_paths(["*/x"], paths)
        self.assertEqual(expected, ("a/x", "b/x", "c/x"))
        self.assertEqual(filter_paths(["*/x"], list(reversed(paths))), expected)

    def test_negation(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "src/gen/keep.py"]
        rules = ("src/**", "!src/gen/**", "src/gen/keep.py")
        self.assertEqual(filter_paths(rules, paths), ("src/a.py", "src/gen/keep.py"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["a"]), ())
        self.assertEqual(filter_paths(["*"], []), ())

    def test_unicode_and_spaces(self) -> None:
        self.assertEqual(filter_paths(["*.md"], ["é tude.md", "x.txt"]), ("é tude.md",))


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, func, *args, message: str) -> None:  # type: ignore[no-untyped-def]
        with self.assertRaises(GlobError) as ctx:
            func(*args)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_bad_patterns(self) -> None:
        cases = {
            "": "must not be empty",
            "!": "must not be empty",
            "/abs": "must be relative",
            "a//b": "empty segment",
            "a/": "empty segment",
            "../a": "'.' or '..'",
            "a/./b": "'.' or '..'",
            "a/..": "'.' or '..'",
            "\\.\\.": "'.' or '..'",
            "a\n": "control characters",
            "a\x00b": "control characters",
            "a**": "whole path segment",
            "**b/c": "whole path segment",
            "a/***": "whole path segment",
            "[abc": "unterminated",
            "[]": "unterminated",
            "[!]": "unterminated",
            "[a/b]": "unterminated",
            "[z-a]": "invalid range",
            "a\\": "trailing escape",
            "[a\\": "trailing escape",
        }
        for pattern, message in cases.items():
            with self.subTest(pattern=pattern):
                self.assert_error(parse_rule, pattern, message=message)

    def test_bad_paths(self) -> None:
        cases = {
            "": "must not be empty",
            "/etc/passwd": "must be relative",
            "a/../b": "'.' or '..'",
            "..": "'.' or '..'",
            "./a": "'.' or '..'",
            "a//b": "empty segment",
            "a/": "empty segment",
            "a\n": "control characters",
            "a\tb": "control characters",
            "a\x7f": "control characters",
        }
        for path, message in cases.items():
            with self.subTest(path=path):
                self.assert_error(validate_path, path, message=message)
                self.assert_error(match_path, ["*"], path, message=message)

    def test_non_string_values(self) -> None:
        self.assert_error(parse_rule, None, message="must be a string")
        self.assert_error(validate_path, b"a", message="must be a string")
        self.assert_error(parse_rule("a").matches, 1, message="must be a string")

    def test_malformed_sequences(self) -> None:
        self.assert_error(parse_rules, "*.py", message="rules must be a list or tuple")
        self.assert_error(filter_paths, ["*"], "a", message="paths must be a list or tuple")
        self.assert_error(filter_paths, ["*"], {"a"}, message="paths must be a list or tuple")
        self.assert_error(match_path, None, "a", message="rules must be a list or tuple")

    def test_errors_name_the_offending_index(self) -> None:
        self.assert_error(parse_rules, ["a", 3], message="rules[1]: rule must be a string")
        self.assert_error(parse_rules, ["a", "b", "/c"], message="rules[2]: pattern must be relative")
        self.assert_error(filter_paths, ["*"], ["a", "../b"], message="paths[1]:")
        self.assert_error(filter_paths, ["*"], ["a", None], message="paths[1]: path must be a string")


if __name__ == "__main__":
    unittest.main()
