import unittest

from repo_ready.d30b_path_glob_172 import (
    GlobRule,
    PathGlobError,
    compile_pattern,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
    sort_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assertMatches(self, pattern: str, matching: list[str], rejected: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(path, pattern))
        for path in rejected:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(path, pattern))

    def test_literal(self) -> None:
        self.assertMatches("src/a.py", ["src/a.py"], ["src/a.pyc", "src/a_py", "a.py", "src/a.py/x"])

    def test_star_stays_within_segment(self) -> None:
        self.assertMatches("*.py", ["a.py", ".py", ".hidden.py"], ["src/a.py", "a.pyc"])
        self.assertMatches("src/*", ["src/a", "src/b.txt"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assertMatches("a?c", ["abc", "a.c"], ["ac", "abbc", "a/c"])

    def test_character_classes(self) -> None:
        self.assertMatches("[ab].py", ["a.py", "b.py"], ["c.py", "ab.py"])
        self.assertMatches("v[0-9]", ["v0", "v9"], ["va", "v10"])
        self.assertMatches("[!ab]", ["c", "-"], ["a", "b"])
        self.assertMatches("[^ab]", ["c"], ["a"])
        self.assertMatches("[]a]", ["]", "a"], ["b"])
        self.assertMatches("[a-]", ["a", "-"], ["b"])
        self.assertMatches("a[.^]", ["a.", "a^"], ["ax"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertMatches("**", ["a", "a/b/c"], [])
        self.assertMatches("**/b.py", ["b.py", "a/b.py", "a/x/b.py"], ["ab.py", "a/b.pyc"])
        self.assertMatches("a/**", ["a", "a/b", "a/b/c"], ["ab", "b/a"])
        self.assertMatches("a/**/z", ["a/z", "a/b/z", "a/b/c/z"], ["az", "a/zz", "b/a/z"])
        self.assertMatches("a/**/**/z", ["a/z", "a/b/c/z"], ["z"])

    def test_escapes(self) -> None:
        self.assertMatches(r"a\*b", ["a*b"], ["axb"])
        self.assertMatches(r"\[x]", ["[x]"], ["x"])
        self.assertMatches(r"\?", ["?"], ["a"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertMatches("a+b(c).txt", ["a+b(c).txt"], ["aab(c).txt", "a+bc.txt"])

    def test_invalid_patterns(self) -> None:
        bad = [
            "",
            "/abs",
            "a//b",
            "a/",
            "../a",
            "a/../b",
            "a/..",
            "./a",
            "a/./b",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[]",
            "[!]",
            "[a/b]",
            "[z-a]",
            "a\\",
            "a\nb",
            "a\x00b",
            "a\n",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)

    def test_non_string_pattern(self) -> None:
        for pattern in (None, 3, b"a", ["a"]):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                match_path("a", pattern)


class TestValidatePath(unittest.TestCase):
    def test_accepts_relative_paths(self) -> None:
        for path in ("a", "src/pkg/mod.py", ".gitignore", "a/.b/c", "..a", "a b/c"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_malformed_and_traversal(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "..",
            "../a",
            "a/../../b",
            "a/..",
            ".",
            "./a",
            "a//b",
            "a/",
            "a\\b",
            "a\tb",
            "a\n",
            "a\x7f",
            "a\x85",
            None,
            1,
            b"a",
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)

    def test_match_path_validates_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../secret", "**")


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(parse_rule("!!a"), GlobRule("!a", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule(r"\!a")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!a"))
        self.assertFalse(rule.matches("a"))

    def test_rule_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("a/*", negated=True).matches("a/b"))

    def test_invalid_rules(self) -> None:
        for rule in ("", "!", "!/a", "!../a", None, 5):
            with self.subTest(rule=rule), self.assertRaises(PathGlobError):
                parse_rule(rule)

    def test_glob_rule_validation(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")
        with self.assertRaises(PathGlobError):
            GlobRule("a//b")

    def test_parse_rules(self) -> None:
        existing = GlobRule("x")
        self.assertEqual(parse_rules(["a", "!b", existing]), (GlobRule("a"), GlobRule("b", True), existing))
        self.assertEqual(parse_rules([]), ())
        for rules in ("a", b"a", None, 3, ["a", None]):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                parse_rules(rules)


class TestSortPaths(unittest.TestCase):
    def test_sorts_by_segment_and_deduplicates(self) -> None:
        paths = ["b", "a/b", "a-b", "a/a", "a/b", "A"]
        self.assertEqual(sort_paths(paths), ["A", "a/a", "a/b", "a-b", "b"])

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(sort_paths([]), [])
        self.assertEqual(sort_paths(p for p in ("z", "y")), ["y", "z"])

    def test_rejects_invalid(self) -> None:
        for paths in ("a", None, ["a", "../b"], ["a", 1]):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                sort_paths(paths)


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "src/pkg/gen/c_pb2.py",
        "tests/test_a.py",
        "src/pkg/data.json",
    ]

    def test_positive_rules_sorted(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py"]),
            ["src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c_pb2.py", "tests/test_a.py"],
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!**/*_pb2.py", "!*.json", "!src/pkg/*.json"]),
            ["src/pkg/a.py", "src/pkg/b.py"],
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!src/**", "src/pkg/a.py"]
        self.assertEqual(select_paths(self.PATHS, rules), ["src/pkg/a.py", "tests/test_a.py"])

    def test_leading_negation_selects_nothing_alone(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!**"]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), [])
        self.assertEqual(select_paths(self.PATHS, []), [])

    def test_order_independent_and_deduplicated(self) -> None:
        forward = select_paths(self.PATHS + self.PATHS, ["**"])
        backward = select_paths(list(reversed(self.PATHS)), ["**"])
        self.assertEqual(forward, backward)
        self.assertEqual(len(forward), len(self.PATHS))

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            (["/etc/passwd"], ["**"]),
            (["a/../b"], ["**"]),
            ("a", ["**"]),
            (["a"], "**"),
            (["a"], ["a/.."]),
            (["a"], ["[a"]),
        ]
        for paths, rules in cases:
            with self.subTest(paths=paths, rules=rules), self.assertRaises(PathGlobError):
                select_paths(paths, rules)


if __name__ == "__main__":
    unittest.main()
