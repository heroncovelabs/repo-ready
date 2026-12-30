import unittest

from repo_ready.d30b_path_glob_192 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    compile_pattern,
    glob_match,
    parse_rule,
    path_sort_key,
    select_paths,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(glob_match(pattern, path))
        for path in non_matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(glob_match(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/app.py", ["src/app.py"], ["src/app.pyc", "src/app_py", "app.py", "x/src/app.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/a.b.py"], ["src/a/b.py", "a.py", "src/a.pyc"])
        self.assert_matches("*", ["a", "a.b"], ["a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file12.txt"])

    def test_bracket_sets_ranges_and_negation(self) -> None:
        self.assert_matches("v[0-9].txt", ["v0.txt", "v9.txt"], ["va.txt", "v10.txt"])
        self.assert_matches("v[!0-9].txt", ["va.txt"], ["v1.txt"])
        self.assert_matches("v[^ab]", ["vc"], ["va", "vb"])
        self.assert_matches("[]a]", ["]", "a"], ["b"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches("[[:digit:]x]", ["7", "x"], ["a"])
        self.assert_matches("[\\]]", ["]"], ["\\"])
        self.assert_matches("a[+-0]b", ["a+b", "a0b"], ["a/b"])

    def test_escapes_are_literal(self) -> None:
        self.assert_matches("a\\*b", ["a*b"], ["axb"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])
        self.assert_matches("\\*\\*/a", ["**/a"], ["b/a", "a"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py", "a/b/c/test_x.py"], ["tests/a.py"])
        self.assert_matches("src/**/x.py", ["src/x.py", "src/a/x.py", "src/a/b/x.py"], ["x.py", "lib/x.py"])
        self.assert_matches("**/**/a", ["a", "b/a", "b/c/a"], ["b"])

    def test_trailing_double_star_requires_contents(self) -> None:
        self.assert_matches("src/**", ["src/a", "src/a/b.py"], ["src", "lib/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])

    def test_wildcards_skip_hidden_names(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", ["xenv"], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches("**/a.py", ["b/a.py"], [".git/a.py", "b/.c/a.py"])
        self.assert_matches("a*", ["a.b"], [])

    def test_rejects_invalid_patterns(self) -> None:
        bad = [
            "",
            "/abs",
            "a//b",
            "a/",
            "../a",
            "a/../b",
            "./a",
            "a/.",
            "a**",
            "**b/c",
            "a/***",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "[[:nope:]]",
            "[[:digit:",
            "a\\",
            "[a\\",
            "a\\/b",
            "a\nb",
            "a\x00b",
            "a\x7f",
            "x" * (MAX_LENGTH + 1),
            None,
            3,
            b"a",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)  # type: ignore[arg-type]

    def test_boundary_length(self) -> None:
        longest = "x" * MAX_LENGTH
        self.assertTrue(glob_match(longest, longest))
        self.assertTrue(glob_match("a", "a"))


class TestValidatePath(unittest.TestCase):
    def test_accepts_clean_paths(self) -> None:
        for path in ("a", "a/b.py", ".env", "..a", "a/...", "x" * MAX_LENGTH):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_traversal_and_malformed_paths(self) -> None:
        bad = ["", "/etc/passwd", "../x", "a/../../b", "a/..", "./a", "a/./b", "a//b", "a/", "a\nb", "a\tb",
               "x" * (MAX_LENGTH + 1), None, 1, True, ["a"]]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_glob_match_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("**", "../secret")
        with self.assertRaises(GlobError):
            glob_match("*", "a\n")


class TestParseRule(unittest.TestCase):
    def test_plain_and_negated(self) -> None:
        rule = parse_rule("src/*.py")
        self.assertEqual((rule.source, rule.pattern, rule.negated), ("src/*.py", "src/*.py", False))
        negated = parse_rule("!src/*.py")
        self.assertEqual((negated.pattern, negated.negated), ("src/*.py", True))
        self.assertTrue(negated.matches("src/a.py"))
        self.assertIsInstance(negated, GlobRule)

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule("\\!keep")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!keep"))

    def test_rules_compare_by_text(self) -> None:
        self.assertEqual(parse_rule("a/*"), parse_rule("a/*"))
        self.assertNotEqual(parse_rule("a/*"), parse_rule("!a/*"))

    def test_rejects_invalid_rules(self) -> None:
        for rule in ("", "!", "!/abs", "!../a", "!a//b", "!\\", None, 2):
            with self.subTest(rule=rule), self.assertRaises(GlobError):
                parse_rule(rule)  # type: ignore[arg-type]

    def test_double_bang_negates_literal_bang(self) -> None:
        rule = parse_rule("!!x")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.matches("!x"))


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "src/pkg/gen/c.py",
        "tests/test_a.py",
        "src-old/x.py",
        "src/pkg/a.py",
    ]

    def test_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py"]),
            ("src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py", "src-old/x.py", "tests/test_a.py"),
        )

    def test_order_independent(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["**"]), select_paths(list(reversed(self.PATHS)), ["**"]))

    def test_negation_last_match_wins(self) -> None:
        rules = ["src/**", "!src/pkg/gen/**", "src/pkg/gen/c.py"]
        self.assertEqual(select_paths(self.PATHS, rules), ("src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py"))
        self.assertEqual(select_paths(self.PATHS, rules[:2]), ("src/pkg/a.py", "src/pkg/b.py"))

    def test_leading_negation_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!**"]), ())
        self.assertEqual(select_paths(self.PATHS, ["**", "!**"]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(self.PATHS, []), ())
        self.assertEqual(select_paths((), ()), ())

    def test_sort_key_is_segment_wise(self) -> None:
        self.assertLess(path_sort_key("a/b"), path_sort_key("a-b"))
        with self.assertRaises(GlobError):
            path_sort_key("../a")

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ("a.py", ["**"]),
            (["a.py"], "**"),
            (None, ["**"]),
            (["a.py"], None),
            ({"a.py"}, ["**"]),
            (["a.py", "../b.py"], ["**"]),
            (["a.py", 5], ["**"]),
            (["a.py", ""], ["**"]),
            (["a.py"], ["**", "!"]),
            (["a.py"], ["**", "[x"]),
            (["a.py"], [None]),
        ]
        for paths, rules in cases:
            with self.subTest(paths=paths, rules=rules), self.assertRaises(GlobError):
                select_paths(paths, rules)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
