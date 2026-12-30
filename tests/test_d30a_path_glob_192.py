import unittest

from repo_ready.d30a_path_glob_192 import (
    GlobRule,
    PathGlobError,
    compile_glob,
    filter_paths,
    is_selected,
    match_path,
    parse_rule,
    path_sort_key,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in non_matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src/b.py", "x/src/a.py", "src"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/x.y.py"], ["src/a/b.py", "a.py"])
        self.assert_matches("*", ["a", "README.md"], ["a/b"])
        self.assert_matches("a*", ["a", "abc"], ["ba"])

    def test_question_mark(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file12.txt", "file/.txt"])

    def test_bracket_sets(self) -> None:
        self.assert_matches("v[0-9].md", ["v0.md", "v9.md"], ["va.md", "v10.md"])
        self.assert_matches("v[!0-9].md", ["va.md"], ["v1.md"])
        self.assert_matches("v[^ab].md", ["vc.md"], ["va.md", "vb.md"])
        self.assert_matches("[]]x", ["]x"], ["ax"])
        self.assert_matches("[a-]x", ["ax", "-x"], ["bx"])
        self.assert_matches("[\\]]x", ["]x"], ["x", "]]x"])

    def test_backslash_escapes(self) -> None:
        self.assert_matches("a\\*b", ["a*b"], ["axb"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])
        self.assert_matches("\\!keep", ["!keep"], ["keep"])

    def test_double_star(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py", "a/b/c/test_x.py"], ["tests/a.py"])
        self.assert_matches("src/**", ["src/a", "src/a/b/c.py"], ["src", "lib/a"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb", "b"])
        self.assert_matches("**", ["a", "a/b/c"], [])

    def test_leading_dot_requires_explicit_match(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", ["xenv"], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches("**/*.py", ["a/b.py"], [".venv/b.py", "a/.hidden/b.py", ".b.py"])
        self.assert_matches(".github/**", [".github/workflows/ci.yml"], [".github/.cache/x"])
        self.assert_matches("a.*", ["a.b"], [])

    def test_compile_glob_is_full_match_regex(self) -> None:
        regex = compile_glob("src/*.py")
        self.assertIsNotNone(regex.fullmatch("src/a.py"))
        self.assertIsNone(regex.fullmatch("src/a.py\n"))
        self.assertIs(compile_glob("src/*.py"), regex)


class TestValidation(unittest.TestCase):
    def test_bad_patterns(self) -> None:
        bad = [
            "",
            "/abs/*.py",
            "a//b",
            "a/",
            "../x",
            "a/../b",
            "./a",
            "a/.",
            "\\.\\./x",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "a\\",
            "[a\\",
            "[a-\\",
            "a\nb",
            "a.py\n",
            "a\x00b",
            "a\tb",
            "a\x9fb",
            "!a",
            None,
            3,
            b"a",
            ["a"],
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_glob(pattern)

    def test_bad_paths(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "../secret",
            "a/../../b",
            "a/..",
            "./a",
            "a/./b",
            "a//b",
            "a/",
            "a\\b",
            "..\\x",
            "a\n",
            "a\rb",
            "a\x7f",
            "a\x85b",
            None,
            1,
            ("a",),
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)
            with self.subTest(path=path, via="match_path"), self.assertRaises(PathGlobError):
                match_path("**", path)

    def test_valid_paths_pass_through(self) -> None:
        for path in ("a", "a/b.c", ".env", "dir with space/x", "a..b", "...", "ünï/cödé"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_path_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**"))
        self.assertEqual(parse_rule("!*.log"), GlobRule("*.log", negated=True))
        self.assertEqual(str(parse_rule("!*.log")), "!*.log")
        self.assertEqual(str(parse_rule("*.log")), "*.log")

    def test_parse_rule_rejects_malformed(self) -> None:
        for text in ("", "!", "!!a", "!/a", "!../a", "!a\n", None, 5):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                parse_rule(text)

    def test_glob_rule_validates(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a/../b")
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")

    def test_rule_matches_ignores_negation(self) -> None:
        rule = GlobRule("*.log", negated=True)
        self.assertTrue(rule.matches("x.log"))
        self.assertFalse(rule.matches("x.txt"))
        with self.assertRaises(PathGlobError):
            rule.matches("../x.log")

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/**/*.pyc", "src/keep.pyc"]
        self.assertTrue(is_selected(rules, "src/a.py"))
        self.assertFalse(is_selected(rules, "src/b/c.pyc"))
        self.assertTrue(is_selected(rules, "src/keep.pyc"))
        self.assertFalse(is_selected(rules, "lib/a.py"))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertFalse(is_selected(["!**"], "a"))
        self.assertFalse(is_selected([], "a"))


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "src/a.py",
        "src/pkg/__pycache__/b.pyc",
        "README.md",
        "src-old/x.py",
        "src/pkg/b.py",
        ".venv/lib/site.py",
        "tests/test_a.py",
    ]

    def test_selects_sorted_unique_matches(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py", "!tests/**"], self.PATHS),
            ("src/a.py", "src/pkg/b.py", "src-old/x.py"),
        )

    def test_order_independent_of_input(self) -> None:
        rules = [GlobRule("**"), parse_rule("!**/*.pyc")]
        self.assertEqual(filter_paths(rules, self.PATHS), filter_paths(rules, list(reversed(self.PATHS))))

    def test_segment_sort_order(self) -> None:
        paths = ["a-b", "a/b", "a/a/z", "B", "a"]
        self.assertEqual(filter_paths(["**"], paths), ("B", "a", "a/a/z", "a/b", "a-b"))
        self.assertEqual(path_sort_key("a/b/c"), ("a", "b", "c"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths(["nothing/*"], self.PATHS), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(filter_paths((r for r in ["*.md"]), (p for p in self.PATHS)), ("README.md",))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ("**", self.PATHS),
            (["**"], "src/a.py"),
            (["**"], ["src/a.py", None]),
            (["**"], ["src/a.py", "../escape"]),
            (["**", 7], self.PATHS),
            (["**", "/abs"], self.PATHS),
            (["!"], self.PATHS),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(PathGlobError):
                filter_paths(rules, paths)

    def test_malformed_path_rejected_even_if_unselected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["nothing"], ["ok", "a//b"])


if __name__ == "__main__":
    unittest.main()
