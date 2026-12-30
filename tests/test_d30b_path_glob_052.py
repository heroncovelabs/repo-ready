import unittest

from repo_ready.d30b_path_glob_052 import (
    MAX_LENGTH,
    GlobRule,
    GlobRuleSet,
    MatchDecision,
    PathGlobError,
    compile_pattern,
    filter_paths,
    glob_match,
    sort_paths,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(glob_match(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(glob_match(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src", "x/src/a.py"])

    def test_star_stays_in_segment(self) -> None:
        self.assert_matches("*.py", ["a.py", ".py", ".hidden.py"], ["src/a.py", "a.pyc"])
        self.assert_matches("src/*", ["src/a", "src/b.txt"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("?.md", ["a.md"], ["ab.md", ".md", "a/b.md"])

    def test_brackets(self) -> None:
        self.assert_matches("[abc].txt", ["a.txt", "c.txt"], ["d.txt", "ab.txt"])
        self.assert_matches("v[0-9]", ["v0", "v9"], ["va", "v10"])
        self.assert_matches("[!a]x", ["bx", ".x"], ["ax"])
        self.assert_matches("[^a]x", ["bx"], ["ax"])
        self.assert_matches("[]a]", ["]", "a"], ["b"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches("[[:digit:]][[:upper:]]", ["1A"], ["aA", "11"])
        self.assert_matches("[[:alpha:]_]*", ["x1", "_1"], ["1x"])

    def test_escapes(self) -> None:
        self.assert_matches(r"a\*b", ["a*b"], ["axb"])
        self.assert_matches(r"\[x\]", ["[x]"], ["x"])
        self.assert_matches(r"\!keep", ["!keep"], ["keep"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a.b+(c)", ["a.b+(c)"], ["axb+(c)", "a.bb(c)"])

    def test_double_star(self) -> None:
        self.assert_matches("**", ["a", "a/b/c"], [])
        self.assert_matches("**/*.py", ["a.py", "x/a.py", "x/y/a.py"], ["a.txt", "x/a.pyc"])
        self.assert_matches("src/**", ["src", "src/a", "src/a/b"], ["srcx", "lib/src"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb", "a/b/c", "b"])
        self.assert_matches("a/**/**/b", ["a/b", "a/x/y/b"], ["a/x/c"])

    def test_boundary_length(self) -> None:
        longest = "a" * MAX_LENGTH
        self.assertTrue(glob_match(longest, longest))
        self.assertTrue(glob_match("*", longest))
        with self.assertRaises(PathGlobError):
            glob_match("*", longest + "a")
        with self.assertRaises(PathGlobError):
            glob_match(longest + "a", "a")


class TestValidation(unittest.TestCase):
    def test_valid_paths_are_returned(self) -> None:
        for path in ("a", "a/b.c", "with space/x", "..a/b..", ".hidden"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_bad_paths(self) -> None:
        bad = [
            None,
            3,
            b"a",
            "",
            "/abs",
            "a//b",
            "a/",
            "../a",
            "a/../b",
            "a/..",
            "..",
            "./a",
            "a/.",
            "a\\b",
            "a\nb",
            "a\n",
            "a\x00",
            "a\x7f",
            "a\x85",
            "a" * (MAX_LENGTH + 1),
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)
            with self.subTest(path=path, via="glob_match"), self.assertRaises(PathGlobError):
                glob_match("**", path)

    def test_rejects_bad_patterns(self) -> None:
        bad = [
            None,
            ["*"],
            "",
            "/src/*",
            "src//*",
            "src/",
            "../*",
            "src/../*",
            "./*",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[!",
            "[]",
            "[z-a]",
            "[a\\]",
            "[[:nope:]]",
            "[[:alpha]",
            "a[/]b",
            "a\\",
            "a\\b",
            "a\\/b",
            "*\n",
            "a" * (MAX_LENGTH + 1),
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestGlobRule(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(GlobRule.parse("src/**"), GlobRule("src/**"))
        self.assertEqual(GlobRule.parse("!*.tmp"), GlobRule("*.tmp", negated=True))
        self.assertEqual(GlobRule.parse(r"\!x"), GlobRule(r"\!x"))
        self.assertEqual(str(GlobRule("*.tmp", negated=True)), "!*.tmp")
        self.assertEqual(str(GlobRule("a")), "a")

    def test_matches(self) -> None:
        rule = GlobRule.parse("!**/*.tmp")
        self.assertTrue(rule.matches("a/b.tmp"))
        self.assertFalse(rule.matches("a/b.txt"))
        with self.assertRaises(PathGlobError):
            rule.matches("../b.tmp")

    def test_rejects_bad_rules(self) -> None:
        for text in ("", "!", "!!a", "!/a", "!a/..", None, 1):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")
        with self.assertRaises(PathGlobError):
            GlobRule("../a")


class TestGlobRuleSet(unittest.TestCase):
    RULES = ["src/**", "!**/*.tmp", "src/keep.tmp", "docs/*.md"]

    def test_last_matching_rule_wins(self) -> None:
        rules = GlobRuleSet.parse(self.RULES)
        self.assertEqual(rules.decide("src/a.py"), MatchDecision("src/a.py", True, GlobRule("src/**")))
        self.assertEqual(
            rules.decide("src/x/a.tmp"),
            MatchDecision("src/x/a.tmp", False, GlobRule("**/*.tmp", negated=True)),
        )
        self.assertEqual(
            rules.decide("src/keep.tmp"),
            MatchDecision("src/keep.tmp", True, GlobRule("src/keep.tmp")),
        )
        self.assertEqual(rules.decide("lib/a.py"), MatchDecision("lib/a.py", False, None))

    def test_filter_sorts_and_deduplicates(self) -> None:
        paths = [
            "src/z.py",
            "docs/b.md",
            "src/a/b.py",
            "src/a.tmp",
            "src/keep.tmp",
            "docs/sub/c.md",
            "src/z.py",
            "src/a-b.py",
            "README.md",
        ]
        expected = ("docs/b.md", "src/a/b.py", "src/a-b.py", "src/keep.tmp", "src/z.py")
        self.assertEqual(filter_paths(self.RULES, paths), expected)
        self.assertEqual(filter_paths(self.RULES, reversed(paths)), expected)

    def test_negation_only_and_empty_inputs(self) -> None:
        self.assertEqual(filter_paths(["!**"], ["a", "b"]), ())
        self.assertEqual(filter_paths([], ["a", "b"]), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(GlobRuleSet().decide("a"), MatchDecision("a", False, None))

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["ok", "../escape"])
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["ok", None])
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], "abc")
        with self.assertRaises(PathGlobError):
            filter_paths("**", ["a"])
        with self.assertRaises(PathGlobError):
            filter_paths(["**", "[bad"], ["a"])
        with self.assertRaises(PathGlobError):
            GlobRuleSet(("**",))
        with self.assertRaises(PathGlobError):
            GlobRuleSet([GlobRule("**")])
        with self.assertRaises(PathGlobError):
            GlobRuleSet.parse(["**"]).decide("/abs")


class TestSortPaths(unittest.TestCase):
    def test_segment_order(self) -> None:
        self.assertEqual(
            sort_paths(["b", "a/c", "a-b", "a/b", "A", "a/b"]),
            ("A", "a/b", "a/c", "a-b", "b"),
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())


if __name__ == "__main__":
    unittest.main()
