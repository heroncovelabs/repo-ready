import dataclasses
import unittest

from repo_ready.d28f_path_glob_032 import (
    GlobRule,
    PathGlobError,
    filter_paths,
    match_path,
    normalize_path,
    normalize_pattern,
    parse_rules,
)

INVALID = ["", "/abs", "a/../b", "..", "a//b", "a\\b", "a\x00b", "./", "."]


class TestNormalize(unittest.TestCase):
    def test_drops_dot_segments_and_trailing_slash(self) -> None:
        self.assertEqual(normalize_path("./a/./b/"), "a/b")
        self.assertEqual(normalize_path("a"), "a")
        self.assertEqual(normalize_pattern("./src/**/"), "src/**")

    def test_dotfiles_are_ordinary_names(self) -> None:
        self.assertEqual(normalize_path(".github/workflows"), ".github/workflows")
        self.assertEqual(normalize_path("a/...b"), "a/...b")

    def test_rejects_invalid_values(self) -> None:
        for value in [*INVALID, None, 3, b"a"]:
            with self.subTest(value=value):
                with self.assertRaises(PathGlobError):
                    normalize_path(value)
                with self.assertRaises(PathGlobError):
                    normalize_pattern(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestMatchPath(unittest.TestCase):
    def test_single_segment_wildcards(self) -> None:
        cases = [
            ("*.py", "a.py", True),
            ("*.py", "src/a.py", False),
            ("src/*.py", "src/a.py", True),
            ("src/*", "src/pkg/a.py", False),
            ("?.py", "a.py", True),
            ("?.py", "ab.py", False),
            ("a?b", "a/b", False),
            ("*", ".hidden", True),
            ("*.PY", "a.py", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_bracket_expressions(self) -> None:
        cases = [
            ("[abc].txt", "b.txt", True),
            ("[abc].txt", "d.txt", False),
            ("[a-c]1", "c1", True),
            ("[!a-c]1", "c1", False),
            ("[!a-c]1", "d1", True),
            ("[]]", "]", True),
            ("[", "[", True),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_recursive_segment(self) -> None:
        cases = [
            ("**", "a", True),
            ("**", "a/b/c", True),
            ("**/*.py", "a.py", True),
            ("**/*.py", "a/b/c.py", True),
            ("**/*.py", "a/b/c.txt", False),
            ("src/**", "src", True),
            ("src/**", "src/a/b", True),
            ("src/**", "lib/a", False),
            ("a/**/b", "a/b", True),
            ("a/**/b", "a/x/y/b", True),
            ("a/**/b", "a/x/y/c", False),
            ("a/**/**/b", "a/b", True),
            ("**/tests/**/test_*.py", "pkg/tests/unit/test_x.py", True),
            ("**/tests/**/test_*.py", "pkg/test/unit/test_x.py", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_double_star_inside_segment_does_not_cross_slash(self) -> None:
        self.assertTrue(match_path("a**b", "axyb"))
        self.assertFalse(match_path("a**b", "a/b"))

    def test_literal_and_normalized_inputs(self) -> None:
        self.assertTrue(match_path("src/app.py", "./src/app.py"))
        self.assertTrue(match_path("./src/", "src"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))

    def test_rejects_traversal_and_malformed_input(self) -> None:
        for value in INVALID:
            with self.subTest(value=value):
                with self.assertRaises(PathGlobError):
                    match_path(value, "a")
                with self.assertRaises(PathGlobError):
                    match_path("*", value)
        with self.assertRaises(PathGlobError):
            match_path("**", "a/../../etc/passwd")


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("!build/**"), GlobRule("build/**", negated=True))
        self.assertEqual(GlobRule.parse("./src/*.py"), GlobRule("src/*.py"))
        self.assertEqual(str(GlobRule.parse("!./a/")), "!a")
        self.assertEqual(str(GlobRule("a/*")), "a/*")

    def test_matches_and_is_frozen(self) -> None:
        rule = GlobRule("**/*.md")
        self.assertTrue(rule.matches("docs/x.md"))
        self.assertFalse(rule.matches("docs/x.txt"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]

    def test_rejects_invalid_rules(self) -> None:
        for text in ["!", "!/abs", "!../x", "", "a/../b", None]:
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_parse_rules(self) -> None:
        self.assertEqual(
            parse_rules(["src/**", "!src/vendor/**"]),
            (GlobRule("src/**"), GlobRule("src/vendor/**", negated=True)),
        )
        self.assertEqual(parse_rules([]), ())
        with self.assertRaises(PathGlobError):
            parse_rules("src/**")
        with self.assertRaises(PathGlobError):
            parse_rules(["ok", 7])


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/app/main.py",
        "src/app/util.py",
        "src/vendor/lib.py",
        "src/vendor/keep.py",
        "README.md",
        "docs/guide.md",
    ]

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!src/vendor/**", "src/vendor/keep.py"]
        self.assertEqual(
            filter_paths(self.PATHS, rules),
            ("src/app/main.py", "src/app/util.py", "src/vendor/keep.py"),
        )

    def test_accepts_rule_objects(self) -> None:
        rules = parse_rules(["**/*.md", "!README.md"])
        self.assertEqual(filter_paths(self.PATHS, rules), ("docs/guide.md",))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["!**"]), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_sorted_deduplicated_and_order_independent(self) -> None:
        paths = ["b/x", "a-b", "a/b", "./a/b", "a/b/", "A"]
        expected = ("A", "a/b", "a-b", "b/x")
        self.assertEqual(filter_paths(paths, ["**"]), expected)
        self.assertEqual(filter_paths(list(reversed(paths)), ["**"]), expected)

    def test_rejects_malformed_records(self) -> None:
        bad_paths = [["ok", None], ["ok", "../escape"], ["/etc/passwd"], ["a//b"]]
        for paths in bad_paths:
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                filter_paths(paths, ["**"])
        with self.assertRaises(PathGlobError):
            filter_paths("abc", ["**"])
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], "**")
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], ["!"])


if __name__ == "__main__":
    unittest.main()
