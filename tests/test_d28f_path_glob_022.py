import dataclasses
import unittest

from repo_ready.d28f_path_glob_022 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(match_path(pattern, path), f"{pattern!r} should match {path!r}")
        for path in other:
            self.assertFalse(match_path(pattern, path), f"{pattern!r} should not match {path!r}")

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src", "a.py", "src/a.py/x"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("*.py", ["a.py", ".py", ".hidden.py"], ["src/a.py", "a.pyc"])
        self.assert_matches("src/*", ["src/a", "src/b.txt"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("a?c", ["abc", "a.c"], ["ac", "abbc", "a/c"])

    def test_bracket_sets_and_ranges(self) -> None:
        self.assert_matches("[abc].txt", ["a.txt", "c.txt"], ["d.txt", "ab.txt"])
        self.assert_matches("file[0-9]", ["file0", "file9"], ["filea", "file10"])
        self.assert_matches("[!a-c]x", ["dx", "-x"], ["ax", "cx"])
        self.assert_matches("[^a]x", ["bx"], ["ax"])

    def test_bracket_literal_specials(self) -> None:
        self.assert_matches("[]]", ["]"], ["a"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches("[*?]", ["*", "?"], ["a"])

    def test_backslash_escapes(self) -> None:
        self.assert_matches(r"\*.py", ["*.py"], ["a.py"])
        self.assert_matches(r"a\?", ["a?"], ["ab"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).{d}$", ["a+b(c).{d}$"], ["aab(c).{d}$"])

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assert_matches(
            "src/**/*.py",
            ["src/a.py", "src/x/a.py", "src/x/y/z/a.py"],
            ["a.py", "src/a.txt", "lib/src/a.py"],
        )

    def test_recursive_alone_matches_everything(self) -> None:
        self.assert_matches("**", ["a", "a/b", "a/b/c"], [])

    def test_recursive_leading_and_trailing(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py"], ["tests/a.py"])
        self.assert_matches("docs/**", ["docs", "docs/a", "docs/a/b"], ["doc", "src/docs"])

    def test_multiple_recursive_segments(self) -> None:
        self.assert_matches("**/a/**/b", ["a/b", "x/a/y/z/b", "a/a/b"], ["a", "b", "a/c"])

    def test_deep_path_is_fast(self) -> None:
        deep = "/".join(["d"] * 60)
        self.assertFalse(match_path("**/**/**/**/x", deep))
        self.assertTrue(match_path("**/**/**/**/d", deep))


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_only_one_negation_prefix_is_consumed(self) -> None:
        rule = parse_rule("!!a")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.matches("!a"))

    def test_escaped_negation_is_literal(self) -> None:
        rule = parse_rule(r"\!a")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!a"))

    def test_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/gen/c.py", "README.md", "src/a.txt"]

    def test_positive_rules(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py"], self.PATHS),
            ("src/a.py", "src/b.py", "src/gen/c.py"),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py", "!src/gen/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**", "!src/**", "src/gen/c.py"]
        self.assertEqual(select_paths(rules, self.PATHS), ("README.md", "src/gen/c.py"))

    def test_negation_before_positive_is_overridden(self) -> None:
        self.assertEqual(select_paths(["!*.md", "*.md"], self.PATHS), ("README.md",))

    def test_accepts_rule_objects(self) -> None:
        rules = [GlobRule("src/*"), GlobRule("*.txt", negated=True), GlobRule("src/*.txt", True)]
        self.assertEqual(select_paths(rules, self.PATHS), ("src/a.py", "src/b.py"))

    def test_sorted_by_segments_and_deduplicated(self) -> None:
        paths = ["a-b", "a/b", "a/b", "a", "B", "a/a/z"]
        self.assertEqual(select_paths(["**"], paths), ("B", "a", "a/a/z", "a/b", "a-b"))

    def test_order_independent(self) -> None:
        rules = ["**/*.py", "!src/gen/**"]
        self.assertEqual(
            select_paths(rules, self.PATHS), select_paths(rules, list(reversed(self.PATHS)))
        )

    def test_accepts_generators(self) -> None:
        self.assertEqual(select_paths((r for r in ["*.md"]), iter(self.PATHS)), ("README.md",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_single_character_boundaries(self) -> None:
        self.assertEqual(select_paths(["?"], ["a", "ab", "b/c"]), ("a",))


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, message: str, func, *args) -> None:  # type: ignore[no-untyped-def]
        with self.assertRaises(PathGlobError) as ctx:
            func(*args)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_paths(self) -> None:
        cases = {
            "": "non-empty",
            "/etc/passwd": "relative",
            "a//b": "empty segments",
            "a/": "empty segments",
            "../a": "'..'",
            "a/../b": "'..'",
            "./a": "'.' segments",
            "a\x00b": "NUL",
        }
        for path, message in cases.items():
            with self.subTest(path=path):
                self.assert_error(message, match_path, "**", path)

    def test_non_string_path(self) -> None:
        self.assert_error("path must be a string", match_path, "*", 1)
        self.assert_error("path must be a string", select_paths, ["*"], [b"a"])

    def test_invalid_patterns(self) -> None:
        cases = {
            "": "non-empty",
            "/src/*": "relative",
            "src//a": "empty segments",
            "src/": "empty segments",
            "../**": "'..'",
            "a/./b": "'.' segments",
            "a**": "whole path segment",
            "***": "whole path segment",
            "[abc": "unterminated",
            "[]": "unterminated",
            "[a/b]": "unterminated",
            "[z-a]": "invalid range",
            "a\\": "backslash",
        }
        for pattern, message in cases.items():
            with self.subTest(pattern=pattern):
                self.assert_error(message, match_path, pattern, "a")

    def test_invalid_rules(self) -> None:
        self.assert_error("non-empty", parse_rule, "!")
        self.assert_error("rule must be a string", parse_rule, None)
        self.assert_error("negated must be a bool", GlobRule, "a", 1)
        self.assert_error("pattern must be a string", GlobRule, 3)
        self.assert_error("'..'", parse_rule, "!../x")

    def test_malformed_collections(self) -> None:
        self.assert_error("rules must be an iterable", select_paths, "*.py", ["a.py"])
        self.assert_error("paths must be an iterable", select_paths, ["*"], "a.py")
        self.assert_error("paths must be an iterable", select_paths, ["*"], None)
        self.assert_error("rule must be a string or GlobRule", select_paths, [1], ["a"])

    def test_invalid_path_rejected_even_without_rules(self) -> None:
        self.assert_error("'..'", select_paths, [], [".."])


if __name__ == "__main__":
    unittest.main()
