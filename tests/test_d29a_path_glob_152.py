import unittest

from repo_ready.d29a_path_glob_152 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    filter_paths,
    match_path,
    parse_rule,
    parse_rules,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def test_wildcards_stay_within_a_segment(self) -> None:
        self.assertTrue(match_path("*.py", "setup.py"))
        self.assertFalse(match_path("*.py", "src/setup.py"))
        self.assertTrue(match_path("src/*/x.py", "src/pkg/x.py"))
        self.assertFalse(match_path("src/*/x.py", "src/a/b/x.py"))
        self.assertTrue(match_path("file?.txt", "file1.txt"))
        self.assertFalse(match_path("file?.txt", "file.txt"))
        self.assertFalse(match_path("file?.txt", "file12.txt"))

    def test_literal_characters_are_not_regex(self) -> None:
        self.assertTrue(match_path("a+b(c).py", "a+b(c).py"))
        self.assertFalse(match_path("a.py", "abpy"))
        self.assertTrue(match_path("x]", "x]"))

    def test_bracket_expressions(self) -> None:
        self.assertTrue(match_path("v[0-9].txt", "v7.txt"))
        self.assertFalse(match_path("v[0-9].txt", "va.txt"))
        self.assertTrue(match_path("v[!0-9].txt", "va.txt"))
        self.assertFalse(match_path("v[!0-9].txt", "v7.txt"))
        self.assertTrue(match_path("[]]", "]"))
        self.assertTrue(match_path("[!]]", "a"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[^]", "^"))

    def test_globstar_matches_zero_or_more_segments(self) -> None:
        for path in ("a.py", "src/a.py", "src/pkg/deep/a.py"):
            with self.subTest(path=path):
                self.assertTrue(match_path("**/a.py", path))
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertTrue(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "srcx/a"))
        self.assertTrue(match_path("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertFalse(match_path("src/**/test_*.py", "lib/test_x.py"))
        self.assertTrue(match_path("**/**", "a/b"))
        self.assertTrue(match_path("**", "a"))

    def test_leading_dot_must_be_explicit(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertFalse(match_path("**/x.yml", ".github/x.yml"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))
        self.assertTrue(match_path("*.cfg", "a.b.cfg"))

    def test_rule_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_invalid_patterns(self) -> None:
        bad = [
            "",
            " ",
            "a.py\n",
            " a.py",
            "a\x00b",
            "a\x7fb",
            "a\x85b",
            "/abs/*.py",
            "a//b",
            "a/",
            "../*.py",
            "src/../x",
            "./x",
            "a\\*",
            "a**",
            "**b/c",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "[[:alpha:]]",
            "[a-[]",
            "!x",
            "x" * (MAX_LENGTH + 1),
            None,
            3,
            b"*.py",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                match_path(pattern, "a.py")

    def test_invalid_paths(self) -> None:
        bad = [
            "",
            "\n",
            "a.py\n",
            "a.py ",
            "/etc/passwd",
            "a//b",
            "a/",
            "..",
            "../a",
            "a/../../b",
            "./a",
            "a/./b",
            "..\\a",
            "x" * (MAX_LENGTH + 1),
            None,
            ["a"],
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                match_path("**", path)

    def test_length_boundary(self) -> None:
        longest = "x" * MAX_LENGTH
        self.assertEqual(validate_path(longest), longest)
        self.assertTrue(match_path(longest, longest))
        self.assertTrue(match_path("x", "x"))


class TestParseRule(unittest.TestCase):
    def test_plain_and_negated(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_parse_rules_keeps_order(self) -> None:
        self.assertEqual(
            parse_rules(["b/**", "!b/x", "a"]),
            (GlobRule("b/**"), GlobRule("b/x", negated=True), GlobRule("a")),
        )
        self.assertEqual(parse_rules([]), ())

    def test_invalid_rules(self) -> None:
        for text in ("!", "!!x", "! x", "!/abs", "!../x", "", None):
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)
        for lines in ("*.py", None, 5, ["ok", ""], ["ok", 1]):
            with self.subTest(lines=lines), self.assertRaises(GlobError):
                parse_rules(lines)

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("*.py", negated="yes")


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "src/pkg/generated/c.py",
        "tests/test_a.py",
        "src/pkg-x.py",
        ".hidden/d.py",
    ]

    def test_selects_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py"], self.PATHS),
            (
                "src/pkg/a.py",
                "src/pkg/b.py",
                "src/pkg/generated/c.py",
                "src/pkg-x.py",
                "tests/test_a.py",
            ),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/pkg/generated/**", "src/pkg/generated/c.py", "!**/b.py"]
        self.assertEqual(
            filter_paths(rules, self.PATHS),
            ("src/pkg/a.py", "src/pkg/generated/c.py", "src/pkg-x.py"),
        )

    def test_order_independent_and_deduplicated(self) -> None:
        forward = filter_paths(["**"], self.PATHS + self.PATHS)
        backward = filter_paths(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(len(forward), len(set(forward)))
        self.assertNotIn(".hidden/d.py", forward)

    def test_accepts_rule_objects_and_generators(self) -> None:
        rules = (rule for rule in [GlobRule("*.md"), parse_rule("!README.md"), "tests/*"])
        self.assertEqual(filter_paths(rules, iter(self.PATHS)), ("tests/test_a.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths(["!**"], self.PATHS), ())

    def test_invalid_inputs(self) -> None:
        cases = [
            ("**", self.PATHS),
            (None, self.PATHS),
            (["**"], "a.py"),
            (["**"], None),
            ([3], self.PATHS),
            ([""], self.PATHS),
            (["**"], ["ok.py", "../escape.py"]),
            (["**"], ["ok.py", 7]),
            (["**"], ["ok.py", ""]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(GlobError):
                filter_paths(rules, paths)


if __name__ == "__main__":
    unittest.main()
