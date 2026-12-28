import dataclasses
import unittest
from collections.abc import Callable

from repo_ready.d28f_path_glob_222 import GlobError, GlobRule, glob_match, select_paths


class TestSegmentWildcards(unittest.TestCase):
    def test_literal_pattern(self) -> None:
        self.assertTrue(glob_match("src/app.py", "src/app.py"))
        self.assertFalse(glob_match("src/app.py", "src/app.pyc"))
        self.assertFalse(glob_match("src/app.py", "src"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/app.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/app.py"))
        self.assertTrue(glob_match("*", "README"))
        self.assertFalse(glob_match("*", "docs/README"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(glob_match("file?.txt", "file1.txt"))
        self.assertFalse(glob_match("file?.txt", "file.txt"))
        self.assertFalse(glob_match("file?.txt", "file12.txt"))

    def test_bracket_sets_ranges_and_negation(self) -> None:
        self.assertTrue(glob_match("v[0-9].txt", "v7.txt"))
        self.assertFalse(glob_match("v[0-9].txt", "vx.txt"))
        self.assertTrue(glob_match("v[!0-9].txt", "vx.txt"))
        self.assertFalse(glob_match("v[!0-9].txt", "v7.txt"))
        self.assertTrue(glob_match("[]a]", "]"))
        self.assertTrue(glob_match("[a-]", "-"))
        self.assertTrue(glob_match("[^]", "^"))

    def test_escapes_match_literals(self) -> None:
        self.assertTrue(glob_match(r"a\*b", "a*b"))
        self.assertFalse(glob_match(r"a\*b", "axxb"))
        self.assertTrue(glob_match(r"\[x]", "[x]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a+b(1).txt", "a+b(1).txt"))
        self.assertFalse(glob_match("a.txt", "abtxt"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(glob_match("*.PY", "app.py"))


class TestRecursiveWildcard(unittest.TestCase):
    def test_double_star_matches_zero_or_more_segments(self) -> None:
        for path in ("app.py", "src/app.py", "src/pkg/deep/app.py"):
            with self.subTest(path=path):
                self.assertTrue(glob_match("**/app.py", path))
        self.assertFalse(glob_match("**/app.py", "src/app.pyc"))

    def test_double_star_in_middle_and_end(self) -> None:
        self.assertTrue(glob_match("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(glob_match("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertFalse(glob_match("src/**/test_*.py", "lib/a/test_a.py"))
        self.assertTrue(glob_match("src/**", "src/a/b"))
        self.assertTrue(glob_match("src/**", "src"))
        self.assertTrue(glob_match("**", "any/depth/at/all"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(glob_match("**/**/x", "x"))
        self.assertTrue(glob_match("a/**/**/x", "a/b/c/x"))

    def test_many_segments_do_not_explode(self) -> None:
        path = "/".join(["d"] * 60) + "/end"
        self.assertTrue(glob_match("**/d/**/d/**/end", path))
        self.assertFalse(glob_match("**/d/**/d/**/missing", path))


class TestHiddenNames(unittest.TestCase):
    def test_wildcards_skip_leading_dot(self) -> None:
        self.assertFalse(glob_match("*", ".env"))
        self.assertFalse(glob_match("?env", ".env"))
        self.assertFalse(glob_match("[.]env", ".env"))
        self.assertTrue(glob_match(".*", ".env"))
        self.assertTrue(glob_match(r"\.env", ".env"))

    def test_double_star_does_not_enter_hidden_directories(self) -> None:
        self.assertFalse(glob_match("**/config", ".git/config"))
        self.assertTrue(glob_match(".git/**", ".git/hooks/pre-commit"))
        self.assertTrue(glob_match("**/.github/*.yml", "x/.github/ci.yml"))


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        rule = GlobRule.parse("!build/**")
        self.assertEqual(rule, GlobRule("build/**", negated=True))
        self.assertTrue(rule.matches("build/out.o"))

    def test_escaped_bang_is_literal(self) -> None:
        rule = GlobRule.parse(r"\!keep")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!keep"))

    def test_plain_glob_match_treats_bang_literally(self) -> None:
        self.assertTrue(glob_match("!x", "!x"))

    def test_rule_is_frozen_and_comparable(self) -> None:
        rule = GlobRule("*.py")
        self.assertEqual(rule, GlobRule("*.py"))
        self.assertNotEqual(rule, GlobRule("*.py", negated=True))
        self.assertEqual(repr(rule), "GlobRule(pattern='*.py', negated=False)")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/gen/x.py", "docs/a.md", "src/a-b.py"]

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**/*.py", "!src/gen/**", "src/gen/x.py"]
        self.assertEqual(
            select_paths(rules, self.PATHS),
            ("src/a-b.py", "src/a.py", "src/b.py", "src/gen/x.py"),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            select_paths(["**", "!**/*.py"], self.PATHS),
            ("docs/a.md",),
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!docs/**"], self.PATHS), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())

    def test_sorted_by_segment_and_deduplicated(self) -> None:
        paths = ["a-b", "a/b", "a/b", "A", "a"]
        self.assertEqual(select_paths(["**"], paths), ("A", "a", "a/b", "a-b"))

    def test_result_independent_of_input_order(self) -> None:
        rules = ["**/*.py", "!src/gen/**"]
        expected = select_paths(rules, self.PATHS)
        self.assertEqual(select_paths(rules, list(reversed(self.PATHS))), expected)
        self.assertEqual(select_paths(tuple(rules), iter(self.PATHS)), expected)

    def test_accepts_compiled_rules(self) -> None:
        rules = [GlobRule("**"), GlobRule("docs/**", negated=True)]
        self.assertNotIn("docs/a.md", select_paths(rules, self.PATHS))


class TestInvalidInput(unittest.TestCase):
    def assert_glob_error(self, func: Callable[..., object], *args: object, message: str) -> None:
        with self.assertRaises(GlobError) as ctx:
            func(*args)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_traversal_rejected(self) -> None:
        self.assert_glob_error(glob_match, "../*", "a", message="'..' traversal")
        self.assert_glob_error(glob_match, "**", "a/../b", message="'..' traversal")
        self.assert_glob_error(select_paths, ["**"], [".."], message="'..' traversal")

    def test_absolute_rejected(self) -> None:
        self.assert_glob_error(glob_match, "/etc/*", "etc/x", message="must be relative")
        self.assert_glob_error(glob_match, "**", "/etc/passwd", message="must be relative")

    def test_unnormalized_segments_rejected(self) -> None:
        for pattern, path in (("a//b", "a"), ("a/", "a"), ("./a", "a"), ("a", "a//b"),
                              ("a", "a/"), ("a", "./a")):
            with self.subTest(pattern=pattern, path=path):
                self.assert_glob_error(
                    glob_match, pattern, path, message="empty or '.' segments"
                )

    def test_empty_values_rejected(self) -> None:
        self.assert_glob_error(glob_match, "", "a", message="pattern must be a non-empty")
        self.assert_glob_error(glob_match, "a", "", message="path must be a non-empty")
        self.assert_glob_error(GlobRule.parse, "!", message="pattern must be a non-empty")

    def test_wrong_types_rejected(self) -> None:
        self.assert_glob_error(glob_match, None, "a", message="pattern must be a string")
        self.assert_glob_error(glob_match, "a", 3, message="path must be a string")
        self.assert_glob_error(GlobRule.parse, b"a", message="rule must be a string")
        self.assert_glob_error(GlobRule, "a", 1, message="negated must be a bool")
        self.assert_glob_error(select_paths, "**", ["a"], message="rules must be a sequence")
        self.assert_glob_error(select_paths, {"**"}, ["a"], message="rules must be a sequence")
        self.assert_glob_error(select_paths, ["**"], "a", message="paths must be an iterable")
        self.assert_glob_error(select_paths, ["**"], ["a", None], message="path must be a string")

    def test_malformed_patterns_rejected(self) -> None:
        cases = (
            ("a[bc", "unterminated '['"),
            ("a\\", "dangling escape"),
            ("a**b", "'**' must be a whole segment"),
            ("[z-a]", "invalid character range"),
            ("a\x00", "NUL byte"),
        )
        for pattern, message in cases:
            with self.subTest(pattern=pattern):
                self.assert_glob_error(GlobRule, pattern, message=message)

    def test_malformed_paths_rejected(self) -> None:
        self.assert_glob_error(glob_match, "*", "a\x00b", message="NUL byte")
        self.assert_glob_error(glob_match, "*", "a\\b", message="'/' separators")


if __name__ == "__main__":
    unittest.main()
