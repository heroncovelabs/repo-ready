import dataclasses
import unittest

from repo_ready.d30b_path_glob_182 import (
    GlobError,
    GlobPattern,
    filter_paths,
    is_selected,
    parse_patterns,
    validate_path,
)


class TestPatternMatching(unittest.TestCase):
    def assert_matches(self, pattern: str, path: str, expected: bool = True) -> None:
        self.assertEqual(GlobPattern(pattern).matches(path), expected, (pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/app.py", "src/app.py")
        self.assert_matches("src/app.py", "src/app.pyc", False)
        self.assert_matches("src/app.py", "src", False)

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("*.py", "app.py")
        self.assert_matches("*.py", "src/app.py", False)
        self.assert_matches("src/*", "src/app.py")
        self.assert_matches("src/*", "src", False)
        self.assert_matches("a*", "a")

    def test_question_mark_is_exactly_one_char(self) -> None:
        self.assert_matches("?", "a")
        self.assert_matches("?", "ab", False)
        self.assert_matches("file?.txt", "file1.txt")
        self.assert_matches("file?.txt", "file.txt", False)

    def test_bracket_sets(self) -> None:
        self.assert_matches("[abc].txt", "b.txt")
        self.assert_matches("[abc].txt", "d.txt", False)
        self.assert_matches("v[0-9]", "v7")
        self.assert_matches("v[0-9]", "vx", False)
        self.assert_matches("[!a]", "b")
        self.assert_matches("[!a]", "a", False)
        self.assert_matches("[^a]", "a", False)
        self.assert_matches("[]a]", "]")
        self.assert_matches("[a-]", "-")
        self.assert_matches("[\\]]", "]")
        self.assert_matches("[*?]", "*")
        self.assert_matches("[*?]", "x", False)

    def test_escapes_are_literal(self) -> None:
        self.assert_matches("a\\*b", "a*b")
        self.assert_matches("a\\*b", "axb", False)
        self.assert_matches("\\[x]", "[x]")
        self.assert_matches("a.b", "aXb", False)

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assert_matches("**/*.py", "app.py")
        self.assert_matches("**/*.py", "a/b/c/app.py")
        self.assert_matches("src/**", "src")
        self.assert_matches("src/**", "src/a/b")
        self.assert_matches("src/**/test_*.py", "src/test_x.py")
        self.assert_matches("src/**/test_*.py", "src/a/b/test_x.py")
        self.assert_matches("src/**/test_*.py", "lib/test_x.py", False)
        self.assert_matches("**", "anything/at/all")
        self.assert_matches("a/**/**/b", "a/b")

    def test_hidden_segments_need_explicit_dot(self) -> None:
        self.assert_matches("*", ".env", False)
        self.assert_matches("?env", ".env", False)
        self.assert_matches("[.]env", ".env", False)
        self.assert_matches(".*", ".env")
        self.assert_matches("\\.env", ".env")
        self.assert_matches("**/*.py", ".git/hook.py", False)
        self.assert_matches("**/*.py", "a/.cache/x.py", False)
        self.assert_matches("**/.cache/*.py", "a/.cache/x.py")
        self.assert_matches("*.*", "a.b")

    def test_negated_flag_and_literal_bang(self) -> None:
        rule = GlobPattern("!*.log")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.matches("debug.log"))
        literal = GlobPattern("\\!x")
        self.assertFalse(literal.negated)
        self.assertTrue(literal.matches("!x"))
        self.assertTrue(GlobPattern("a!b").matches("a!b"))

    def test_pattern_is_frozen_and_compares_by_source(self) -> None:
        rule = GlobPattern("*.py")
        self.assertEqual(rule, GlobPattern("*.py"))
        self.assertEqual(hash(rule), hash(GlobPattern("*.py")))
        self.assertEqual(repr(rule), "GlobPattern(source='*.py', negated=False)")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.source = "x"  # type: ignore[misc]

    def test_deep_path_does_not_recurse(self) -> None:
        path = "/".join(["d"] * 5000) + "/x.py"
        self.assert_matches("**/x.py", path)
        self.assert_matches("**/y.py", path, False)


class TestInvalidPatterns(unittest.TestCase):
    def test_malformed_patterns_raise(self) -> None:
        bad = [
            "",
            "!",
            "/abs",
            "a//b",
            "a/",
            "./a",
            "a/../b",
            "..",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[!]",
            "[]",
            "[z-a]",
            "abc\\",
            "[a\\",
            "a\nb",
            "a\x00b",
            "a\tb",
            "a\x7fb",
            "a\x85b",
            "!\n",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobPattern(pattern)

    def test_non_string_pattern(self) -> None:
        for value in (None, 1, b"*.py", ["*.py"]):
            with self.subTest(value=value), self.assertRaises(GlobError):
                GlobPattern(value)  # type: ignore[arg-type]

    def test_glob_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestValidatePath(unittest.TestCase):
    def test_valid_paths_returned_unchanged(self) -> None:
        for path in ("a", "src/app.py", ".env", "a/.b/c", "a b/c", "..a", "a..", "-"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_invalid_paths_raise(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "..",
            "../a",
            "a/..",
            "a/../b",
            ".",
            "./a",
            "a/./b",
            "a//b",
            "a/",
            "a\\b",
            "..\\a",
            "a\n",
            "a\x00",
            "a\x9f",
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_non_string_path(self) -> None:
        for value in (None, 3, b"a", ("a",)):
            with self.subTest(value=value), self.assertRaises(GlobError):
                validate_path(value)  # type: ignore[arg-type]

    def test_matches_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            GlobPattern("**").matches("../secret")


class TestRules(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**/*.py", "!src/**/test_*.py", "src/keep/test_me.py"]
        self.assertTrue(is_selected("src/a.py", rules))
        self.assertFalse(is_selected("src/test_a.py", rules))
        self.assertTrue(is_selected("src/keep/test_me.py", rules))
        self.assertFalse(is_selected("docs/a.py", rules))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertFalse(is_selected("a", []))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertFalse(is_selected("a.log", ["!*.log"]))
        self.assertFalse(is_selected("a.txt", ["!*.log"]))

    def test_accepts_parsed_patterns(self) -> None:
        rules = parse_patterns(["*.py", GlobPattern("!x.py")])
        self.assertEqual(rules, (GlobPattern("*.py"), GlobPattern("!x.py")))
        self.assertTrue(is_selected("a.py", rules))
        self.assertFalse(is_selected("x.py", rules))

    def test_invalid_rule_arguments(self) -> None:
        with self.assertRaises(GlobError):
            parse_patterns("*.py")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            parse_patterns(5)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            parse_patterns(["*.py", None])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            is_selected("../a", ["**"])


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "a-b", "a/b", "README.md", "src/a.py", ".hidden"]

    def test_filters_dedupes_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["**"]),
            ("README.md", "a/b", "a-b", "src/a.py", "src/b.py"),
        )

    def test_order_independent(self) -> None:
        rules = ["**/*.py", "!src/b.py"]
        expected = filter_paths(self.PATHS, rules)
        self.assertEqual(expected, ("src/a.py",))
        self.assertEqual(filter_paths(reversed(self.PATHS), rules), expected)
        self.assertEqual(filter_paths(iter(sorted(self.PATHS)), rules), expected)

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_explicit_hidden_rule(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, [".*"]), (".hidden",))

    def test_invalid_arguments(self) -> None:
        cases = [
            ("src/a.py", ["**"]),
            (None, ["**"]),
            (["ok", "../escape"], ["**"]),
            (["ok", ""], ["**"]),
            (["ok", 7], ["**"]),
            (["ok"], "**"),
            (["ok"], ["[bad"]),
        ]
        for paths, rules in cases:
            with self.subTest(paths=paths, rules=rules), self.assertRaises(GlobError):
                filter_paths(paths, rules)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
