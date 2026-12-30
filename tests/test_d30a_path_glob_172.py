import unittest

from repo_ready.d30a_path_glob_172 import (
    MAX_PATH_LENGTH,
    MAX_SEGMENT_LENGTH,
    GlobMatcher,
    GlobRule,
    PathGlobError,
    glob_match,
    match_paths,
    path_sort_key,
    sort_paths,
)


class TestGlobMatch(unittest.TestCase):
    def assertMatches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(glob_match(pattern, path))
        for path in non_matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(glob_match(pattern, path))

    def test_literal(self) -> None:
        self.assertMatches("src/app.py", ["src/app.py"], ["src/app.pyc", "src", "x/src/app.py", "src/app_py"])

    def test_star_stays_within_segment(self) -> None:
        self.assertMatches("src/*.py", ["src/a.py", "src/x.y.py"], ["src/a/b.py", "a.py", "src/a.pyc"])
        self.assertMatches("*", ["a", "README"], ["a/b"])

    def test_question_mark(self) -> None:
        self.assertMatches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file10.txt", "file/.txt"])

    def test_bracket_classes(self) -> None:
        self.assertMatches("v[0-9].txt", ["v0.txt", "v9.txt"], ["va.txt", "v10.txt"])
        self.assertMatches("v[!0-9].txt", ["va.txt"], ["v5.txt"])
        self.assertMatches("v[^ab].txt", ["vc.txt"], ["va.txt", "vb.txt"])
        self.assertMatches("[]a]", ["]", "a"], ["b"])
        self.assertMatches("[a-]", ["a", "-"], ["b"])
        self.assertMatches("[\\]x]", ["]", "x"], ["y"])

    def test_backslash_escapes(self) -> None:
        self.assertMatches("a\\*b", ["a*b"], ["axb"])
        self.assertMatches("\\[x]", ["[x]"], ["x"])
        self.assertMatches("q\\?", ["q?"], ["qa"])

    def test_double_star(self) -> None:
        self.assertMatches(
            "src/**/*.py",
            ["src/a.py", "src/pkg/a.py", "src/pkg/sub/a.py"],
            ["a.py", "lib/src/a.py", "src/a.txt"],
        )
        self.assertMatches("**", ["a", "a/b/c"], [".git", "a/.git/config"])
        self.assertMatches("**/test_*.py", ["test_a.py", "tests/unit/test_a.py"], ["tests/a.py"])
        self.assertMatches("src/**", ["src", "src/a", "src/a/b"], ["lib/a"])
        self.assertMatches("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/x/c"])

    def test_leading_dot_must_be_explicit(self) -> None:
        self.assertMatches("*", ["a"], [".env"])
        self.assertMatches("?env", ["xenv"], [".env"])
        self.assertMatches("[.]env", [], [".env"])
        self.assertMatches(".*", [".env", ".git"], ["env"])
        self.assertMatches("**/*.yml", ["ci/a.yml"], [".github/ci.yml", "x/.github/ci.yml", "ci/.a.yml"])
        self.assertMatches(".github/**/*.yml", [".github/ci.yml", ".github/workflows/ci.yml"], [])

    def test_is_case_sensitive(self) -> None:
        self.assertMatches("*.PY", ["A.PY"], ["a.py"])

    def test_boundary_lengths(self) -> None:
        name = "a" * MAX_SEGMENT_LENGTH
        self.assertTrue(glob_match(name, name))
        self.assertTrue(glob_match("*", name))
        longest = ("a" * 7 + "/") * (MAX_PATH_LENGTH // 8 - 1) + "b" * 8
        self.assertEqual(len(longest), MAX_PATH_LENGTH)
        self.assertTrue(glob_match("**/b*", longest))
        too_long_segment = "a" * (MAX_SEGMENT_LENGTH + 1)
        for pattern, path in (("*", too_long_segment), (too_long_segment, "a"), ("**", longest + "c")):
            with self.subTest(pattern=pattern[:10], path=path[:10]), self.assertRaises(PathGlobError):
                glob_match(pattern, path)


class TestValidation(unittest.TestCase):
    BAD_SHAPES = [
        "",
        "/abs",
        "a//b",
        "a/",
        "./a",
        "a/./b",
        "..",
        "a/../b",
        "a/..",
        "a\nb",
        "a\n",
        "a\x00b",
        "a\tb",
        "a\x7f",
    ]

    def test_rejects_bad_paths(self) -> None:
        for path in [*self.BAD_SHAPES, "a\\b", "..\\x"]:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                glob_match("**", path)

    def test_rejects_bad_patterns(self) -> None:
        bad = [
            *self.BAD_SHAPES,
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "a\\",
            "[a\\",
            "\\.\\.",
            "x/\\.",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                glob_match(pattern, "a")

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value):
                with self.assertRaises(PathGlobError):
                    glob_match(value, "a")  # type: ignore[arg-type]
                with self.assertRaises(PathGlobError):
                    glob_match("a", value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestGlobRule(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(GlobRule.parse("src/*.py"), GlobRule("src/*.py"))
        self.assertEqual(GlobRule.parse("!src/*.py"), GlobRule("src/*.py", negated=True))
        self.assertEqual(GlobRule.parse("!!x"), GlobRule("!x", negated=True))
        self.assertEqual(GlobRule.parse("\\!x"), GlobRule("\\!x"))
        self.assertTrue(GlobRule.parse("\\!x").matches("!x"))

    def test_rejects_malformed_rules(self) -> None:
        for text in ("", "!", "!/abs", "!a/../b", "!a\n"):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)
        for value in (None, 3, ("a",)):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                GlobRule.parse(value)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("[a")


class TestGlobMatcher(unittest.TestCase):
    PATHS = [
        "tests/test_b.py",
        "src/pkg/b.py",
        "README.md",
        "src/a.py",
        "src/pkg/test_util.py",
        "src/pkg/a.pyc",
        "src/a.py",
    ]

    def test_negation_last_rule_wins(self) -> None:
        matcher = GlobMatcher.from_patterns(["**/*.py", "!**/test_*.py", "src/pkg/test_util.py"])
        self.assertEqual(matcher.filter(self.PATHS), ("src/a.py", "src/pkg/b.py", "src/pkg/test_util.py"))
        self.assertTrue(matcher.matches("src/pkg/test_util.py"))
        self.assertFalse(matcher.matches("tests/test_b.py"))

    def test_negation_without_include_selects_nothing(self) -> None:
        self.assertEqual(match_paths(["!**/*.py"], self.PATHS), ())

    def test_filter_is_sorted_deduplicated_and_order_independent(self) -> None:
        expected = ("README.md", "src/a.py", "src/pkg/a.pyc", "src/pkg/b.py", "src/pkg/test_util.py", "tests/test_b.py")
        self.assertEqual(match_paths(["**"], self.PATHS), expected)
        self.assertEqual(match_paths(["**"], list(reversed(self.PATHS))), expected)

    def test_sorting_is_segment_wise(self) -> None:
        self.assertEqual(match_paths(["**"], ["a-b", "a/b", "a.b/c"]), ("a/b", "a-b", "a.b/c"))
        self.assertEqual(path_sort_key("a/b/c"), ("a", "b", "c"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(GlobMatcher().filter(self.PATHS), ())
        self.assertFalse(GlobMatcher().matches("a"))
        self.assertEqual(match_paths([], []), ())
        self.assertEqual(match_paths(["**"], []), ())
        self.assertEqual(GlobMatcher.from_patterns([]).rules, ())

    def test_rules_are_normalized_to_tuple(self) -> None:
        matcher = GlobMatcher([GlobRule("a")])  # type: ignore[arg-type]
        self.assertEqual(matcher.rules, (GlobRule("a"),))
        self.assertEqual(matcher, GlobMatcher.from_patterns(["a"]))

    def test_rejects_malformed_collections(self) -> None:
        for patterns in ("**", b"**", None, 5, ["**", None], ["**", ""], ["a/../b"]):
            with self.subTest(patterns=patterns), self.assertRaises(PathGlobError):
                match_paths(patterns, ["a"])  # type: ignore[arg-type]
        for rules in ("a", None, ["a"], [GlobRule("a"), "b"]):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                GlobMatcher(rules)  # type: ignore[arg-type]

    def test_rejects_malformed_paths_even_when_unmatched(self) -> None:
        for paths in ("a.py", None, ["src/a.py", "../etc/passwd"], ["ok", 1], ["ok", ""], ["ok", "x/"]):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                match_paths(["src/*.py"], paths)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobMatcher.from_patterns(["a"]).matches("/a")


class TestSortPaths(unittest.TestCase):
    def test_sorts_and_deduplicates(self) -> None:
        self.assertEqual(sort_paths(["b", "a/z", "a", "a/z", "A"]), ("A", "a", "a/z", "b"))
        self.assertEqual(sort_paths(iter(())), ())

    def test_rejects_invalid(self) -> None:
        for paths in ("ab", ["a", ".."], ["a", None]):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                sort_paths(paths)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
