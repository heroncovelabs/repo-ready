import dataclasses
import unittest

from repo_ready.d29a_path_glob_022 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    compile_pattern,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(match_path(pattern, path), f"{pattern!r} should match {path!r}")
        for path in other:
            self.assertFalse(match_path(pattern, path), f"{pattern!r} matched {path!r}")

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "a.py", "src/b/a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("*.py", ["a.py", ".py", "x.y.py"], ["src/a.py", "a.pyc"])
        self.assert_matches("src/*", ["src/a", "src/.hidden"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("?.txt", ["a.txt", "?.txt"], [".txt", "ab.txt", "a/b.txt"])

    def test_bracket_sets_and_ranges(self) -> None:
        self.assert_matches("file[0-9]", ["file0", "file9"], ["filea", "file10", "file"])
        self.assert_matches("[abc]", ["a", "c"], ["d", "ab"])
        self.assert_matches("[a-cx]", ["b", "x"], ["d", "-"])
        self.assert_matches("a[+-0]b", ["a+b", "a.b", "a0b"], ["a/b"])

    def test_negated_brackets(self) -> None:
        self.assert_matches("[!a]", ["b", "-"], ["a"])
        self.assert_matches("[^a-c]", ["d"], ["b"])

    def test_bracket_literal_specials(self) -> None:
        self.assert_matches("[]]", ["]"], ["a"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches("[a\\-c]", ["a", "-", "c"], ["b"])
        self.assert_matches("[*?]", ["*", "?"], ["a"])

    def test_escapes(self) -> None:
        self.assert_matches("\\*.py", ["*.py"], ["a.py"])
        self.assert_matches("a\\?", ["a?"], ["ab"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).{1}$", ["a+b(c).{1}$"], ["aab(c).{1}$"])

    def test_double_star_leading(self) -> None:
        self.assert_matches("**/test.py", ["test.py", "a/test.py", "a/b/test.py"], ["a/xtest.py"])

    def test_double_star_middle(self) -> None:
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb", "b", "a/b/c"])

    def test_double_star_trailing(self) -> None:
        self.assert_matches("src/**", ["src/a", "src/a/b/c"], ["src", "lib/a", "srcx/a"])

    def test_double_star_alone_matches_everything(self) -> None:
        self.assert_matches("**", ["a", "a/b", ".git/config"], [])

    def test_consecutive_double_stars(self) -> None:
        self.assert_matches("**/**/*.md", ["a.md", "x/y/a.md"], ["a.txt"])

    def test_unicode(self) -> None:
        self.assert_matches("dé*/ü?", ["déjà/üb"], ["dejà/üb"])


class TestRules(unittest.TestCase):
    def test_parse_plain_and_negated(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_leading_bang_is_literal(self) -> None:
        rule = parse_rule("\\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))
        self.assertTrue(parse_rule("!!x").matches("!x"))

    def test_rule_is_frozen_and_repr_hides_regex(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]
        self.assertEqual(repr(rule), "GlobRule(pattern='a', negated=False)")

    def test_parse_rules_preserves_order(self) -> None:
        rules = parse_rules(["b", "!a", "c"])
        self.assertEqual([(r.pattern, r.negated) for r in rules], [("b", False), ("a", True), ("c", False)])
        self.assertEqual(parse_rules([]), ())
        self.assertEqual(parse_rules(iter(["x"])), (GlobRule("x"),))

    def test_compile_pattern_is_anchored_with_fullmatch(self) -> None:
        regex = compile_pattern("a*")
        self.assertIsNotNone(regex.fullmatch("abc"))
        self.assertIsNone(regex.fullmatch("abc/d"))


class TestSelectPaths(unittest.TestCase):
    paths = ["src/b.py", "src/a.py", "src/a.pyc", "docs/x.md", "README.md", "src/gen/c.py"]

    def test_include_and_negate(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py", "!src/gen/**"], self.paths),
            ("src/a.py", "src/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!**/*.py", "src/gen/*.py"]
        self.assertEqual(select_paths(rules, self.paths), ("src/a.pyc", "src/gen/c.py"))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], self.paths), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.paths), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths([], []), ())

    def test_deterministic_sorted_and_deduplicated(self) -> None:
        paths = ["b", "a-b", "a/b", "a/b", "A"]
        first = select_paths(["**"], paths)
        self.assertEqual(first, ("A", "a/b", "a-b", "b"))
        self.assertEqual(select_paths(["**"], reversed(paths)), first)

    def test_accepts_generators(self) -> None:
        rules = (r for r in ["*.md"])
        self.assertEqual(select_paths(rules, (p for p in self.paths)), ("README.md",))


class TestValidation(unittest.TestCase):
    def assert_rejected(self, func, value, message: str) -> None:
        with self.assertRaises(GlobError) as ctx:
            func(value)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_traversal_rejected_in_paths(self) -> None:
        for path in ["..", "../a", "a/../b", "a/..", ".", "./a", "a/./b"]:
            with self.subTest(path=path):
                self.assert_rejected(validate_path, path, "segment")

    def test_traversal_rejected_in_patterns(self) -> None:
        for pattern in ["..", "../*", "**/../x", "./a", "!../a"]:
            with self.subTest(pattern=pattern):
                self.assert_rejected(parse_rule, pattern, "segment")

    def test_absolute_rejected(self) -> None:
        self.assert_rejected(validate_path, "/etc/passwd", "must be relative")
        self.assert_rejected(compile_pattern, "/**", "must be relative")
        self.assert_rejected(parse_rule, "!/a", "must be relative")

    def test_empty_segments_rejected(self) -> None:
        for value in ["a//b", "a/", "a/b/"]:
            with self.subTest(value=value):
                self.assert_rejected(validate_path, value, "empty segment")
                self.assert_rejected(compile_pattern, value, "empty segment")

    def test_empty_values_rejected(self) -> None:
        self.assert_rejected(validate_path, "", "must not be empty")
        self.assert_rejected(compile_pattern, "", "must not be empty")
        self.assert_rejected(parse_rule, "!", "must not be empty")

    def test_control_characters_rejected(self) -> None:
        for value in ["a\n", "a\x00b", "\tx", "a\rb", "x\x7f", "x\x85"]:
            with self.subTest(value=value):
                self.assert_rejected(validate_path, value, "control characters")
                self.assert_rejected(compile_pattern, value, "control characters")

    def test_backslash_rejected_in_paths(self) -> None:
        self.assert_rejected(validate_path, "..\\secret", "'/' separators")
        self.assert_rejected(validate_path, "a\\b", "'/' separators")

    def test_length_boundary(self) -> None:
        at_limit = "a" * MAX_LENGTH
        self.assertEqual(validate_path(at_limit), at_limit)
        self.assertTrue(match_path(at_limit, at_limit))
        self.assert_rejected(validate_path, at_limit + "a", "longer than")
        self.assert_rejected(compile_pattern, at_limit + "a", "longer than")

    def test_malformed_patterns(self) -> None:
        cases = {
            "a**": "whole segment",
            "**b/c": "whole segment",
            "a/***": "whole segment",
            "abc\\": "ends a segment",
            "[abc": "unterminated",
            "[]": "unterminated",
            "[!]": "unterminated",
            "[a/b]": "unterminated",
            "[a\\": "unterminated",
            "[z-a]": "reversed range",
            "[[:alpha:]]": "not supported",
        }
        for pattern, message in cases.items():
            with self.subTest(pattern=pattern):
                self.assert_rejected(compile_pattern, pattern, message)

    def test_non_string_values_rejected(self) -> None:
        self.assert_rejected(validate_path, None, "must be a string")
        self.assert_rejected(validate_path, b"a", "must be a string")
        self.assert_rejected(compile_pattern, 1, "must be a string")
        self.assert_rejected(parse_rule, ["a"], "must be a string")
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_malformed_collections_rejected(self) -> None:
        self.assert_rejected(parse_rules, "*.py", "not a single string")
        self.assert_rejected(parse_rules, 5, "iterable of strings")
        with self.assertRaises(GlobError):
            select_paths(["**"], "a.py")
        with self.assertRaises(GlobError):
            select_paths(["**"], ["a", None])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["**", 3], ["a"])  # type: ignore[list-item]

    def test_select_paths_validates_every_path(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([], ["ok", "../escape"])
        with self.assertRaises(GlobError):
            select_paths(["!**"], ["a/"])

    def test_match_path_validates_path(self) -> None:
        self.assert_rejected(lambda path: match_path("**", path), "../a", "'..' segment")


if __name__ == "__main__":
    unittest.main()
