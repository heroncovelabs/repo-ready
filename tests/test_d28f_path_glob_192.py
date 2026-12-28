import unittest

from repo_ready.d28f_path_glob_192 import (
    GlobRule,
    PathGlobError,
    match_path,
    normalize_path,
    parse_rule,
    select_paths,
)


class TestNormalizePath(unittest.TestCase):
    def test_drops_dot_segments(self) -> None:
        self.assertEqual(normalize_path("./src/./a.py"), "src/a.py")
        self.assertEqual(normalize_path("a"), "a")

    def test_rejects_malformed_paths(self) -> None:
        for path in ("", "/etc/passwd", "a//b", "a/", "../a", "a/../b", "a/..", ".", "./.", "a\x00b"):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                normalize_path(path)

    def test_rejects_non_strings(self) -> None:
        for path in (None, 3, b"a", ["a"]):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                normalize_path(path)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, yes: list[str], no: list[str]) -> None:
        for path in yes:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in no:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py", "./src/a.py"], ["src/a.pyc", "src/b.py", "a.py"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+(b).py", ["a+(b).py"], ["aa(b).py", "a+b.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/x.y.py"], ["src/a/b.py", "a.py"])
        self.assert_matches("*", ["a", "README.md"], ["a/b"])
        self.assert_matches("a*", ["a", "abc"], ["ba"])

    def test_question_mark_matches_one_character(self) -> None:
        self.assert_matches("?.txt", ["a.txt"], ["ab.txt", ".txt", "a/.txt"])

    def test_bracket_expressions(self) -> None:
        self.assert_matches("[abc].py", ["a.py", "c.py"], ["d.py", "ab.py"])
        self.assert_matches("[a-c]x", ["bx"], ["dx", "-x"])
        self.assert_matches("[!a-c]x", ["dx", "-x"], ["ax"])
        self.assert_matches("[^a]x", ["bx"], ["ax"])
        self.assert_matches("[]]x", ["]x"], ["ax"])
        self.assert_matches("[!]]x", ["ax"], ["]x"])
        self.assert_matches("[a-]x", ["ax", "-x"], ["bx"])
        self.assert_matches("[\\]x", ["\\x"], ["ax"])

    def test_escape(self) -> None:
        self.assert_matches("\\*.py", ["*.py"], ["a.py"])
        self.assert_matches("a\\?", ["a?"], ["ab"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py", "a/b/test_c.py"], ["tests/a.py"])
        self.assert_matches("src/**/x.py", ["src/x.py", "src/a/x.py", "src/a/b/x.py"], ["x.py", "srcx.py"])
        self.assert_matches("src/**/**/x.py", ["src/x.py", "src/a/b/x.py"], ["x.py"])

    def test_trailing_double_star_matches_descendants_only(self) -> None:
        self.assert_matches("src/**", ["src/a", "src/a/b.py"], ["src", "srcx/a", "lib/src/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])

    def test_wildcards_skip_leading_dots(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", ["xenv"], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches("**/*.yml", ["ci/a.yml"], [".github/a.yml", "ci/.a.yml"])
        self.assert_matches(".*", [".env", ".gitignore"], ["env"])
        self.assert_matches(".github/**", [".github/workflows/ci.yml"], [])
        self.assert_matches("a*", ["a.b"], [])

    def test_dot_segments_in_pattern_are_dropped(self) -> None:
        self.assertTrue(match_path("./src/./*.py", "src/a.py"))

    def test_rejects_malformed_patterns(self) -> None:
        bad = [
            "",
            "/abs/*",
            "../*",
            "a/**/../b",
            "a//b",
            "a/",
            "**.py",
            "a**",
            "src/***",
            "[abc",
            "a[",
            "x\\",
            "[z-a]",
            "a/[b/c]",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                match_path(pattern, "a")

    def test_rejects_traversal_paths(self) -> None:
        for path in ("../secret", "a/../../b", "/etc/passwd"):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                match_path("**", path)

    def test_rejects_non_string_arguments(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path(None, "a")
        with self.assertRaises(PathGlobError):
            match_path("*", 1)


class TestGlobRule(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**"))
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule("\\!important.txt")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important.txt"))

    def test_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_rejects_invalid_rules(self) -> None:
        for text in ("", "!", "!/abs", "!../x", "[", None, 5):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                parse_rule(text)
        with self.assertRaises(PathGlobError):
            GlobRule("*.py", negated="yes")
        with self.assertRaises(PathGlobError):
            GlobRule(3)

    def test_is_frozen(self) -> None:
        rule = GlobRule("*.py")
        with self.assertRaises(AttributeError):
            rule.pattern = "*.txt"


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "src/pkg/a.py",
        "src/gen/out.py",
        "src/gen/keep.py",
        "README.md",
        "tests/test_a.py",
        ".github/ci.yml",
    ]

    def test_happy_path_with_negation(self) -> None:
        selected = select_paths(self.PATHS, ["**/*.py", "!src/gen/**", "src/gen/keep.py"])
        self.assertEqual(selected, ("src/gen/keep.py", "src/pkg/a.py", "src/pkg/b.py", "tests/test_a.py"))

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(select_paths(["a.py"], ["!a.py", "*.py"]), ("a.py",))
        self.assertEqual(select_paths(["a.py"], ["*.py", "!a.py"]), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!*.md"]), ())

    def test_accepts_rule_objects(self) -> None:
        rules = [GlobRule("**"), GlobRule("src/**", negated=True)]
        self.assertEqual(select_paths(self.PATHS, rules), ("README.md", "tests/test_a.py"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(self.PATHS, []), ())

    def test_deduplicates_and_sorts_by_segment(self) -> None:
        paths = ["a-b", "./a/b", "a/b", "A", "a/c", "a"]
        self.assertEqual(select_paths(paths, ["**"]), ("A", "a", "a/b", "a/c", "a-b"))

    def test_order_is_independent_of_input_order(self) -> None:
        rules = ["**/*.py", "!src/gen/**"]
        self.assertEqual(select_paths(self.PATHS, rules), select_paths(reversed(self.PATHS), rules))

    def test_accepts_generators(self) -> None:
        self.assertEqual(select_paths((p for p in ["b", "a"]), iter(["*"])), ("a", "b"))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ("a.py", ["*"]),
            (["a.py"], "*"),
            (None, ["*"]),
            (["a.py"], None),
            (["a.py", 3], ["*"]),
            (["../a.py"], ["*"]),
            (["a.py"], ["*", 3]),
            (["a.py"], ["!"]),
        ]
        for paths, rules in cases:
            with self.subTest(paths=paths, rules=rules), self.assertRaises(PathGlobError):
                select_paths(paths, rules)


if __name__ == "__main__":
    unittest.main()
