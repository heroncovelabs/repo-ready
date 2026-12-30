import unittest

from repo_ready.d30b_path_glob_072 import (
    GlobMatcher,
    GlobRule,
    PathGlobError,
    compile_pattern,
    filter_paths,
    match_path,
    sort_key,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal_matches_whole_path(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "xsrc/a.py", "src/a.py/b", "src"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b_c.py"], ["src/pkg/a.py", "a.py", "src/a.txt"])
        self.assert_matches("*", ["a", "file.txt"], ["a/b", ".hidden"])

    def test_question_mark_and_classes(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file10.txt", "file/.txt"])
        self.assert_matches("v[0-9].md", ["v0.md", "v9.md"], ["va.md", "v10.md"])
        self.assert_matches("v[!0-9].md", ["va.md", "v-.md"], ["v1.md"])
        self.assert_matches("v[^ab].md", ["vc.md"], ["va.md", "vb.md"])
        self.assert_matches("[]]x", ["]x"], ["ax"])
        self.assert_matches("[!]]x", ["ax"], ["]x"])
        self.assert_matches("a[-z]", ["a-", "az"], ["ab"])
        self.assert_matches("a[b-]", ["ab", "a-"], ["ac"])

    def test_backslash_escapes(self) -> None:
        self.assert_matches(r"\*.txt", ["*.txt"], ["a.txt"])
        self.assert_matches(r"a\?", ["a?"], ["ab"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(1).{x}$", ["a+b(1).{x}$"], ["aab1.x"])

    def test_double_star_matches_any_depth(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py", "a/b/c/test_x.py"], ["tests/a.py"])
        self.assert_matches("src/**/*.py", ["src/a.py", "src/p/q/a.py"], ["a.py", "src/a.txt"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb", "ab"])

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assert_matches("docs/**", ["docs/a.md", "docs/x/y/z"], ["docs", "doc/a.md"])
        self.assert_matches("**", ["a", "a/b/c"], [".git/config", "a/.env"])

    def test_wildcards_never_match_leading_dot(self) -> None:
        self.assert_matches("*", [], [".env"])
        self.assert_matches("?env", [], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches("**/*.cfg", ["a/b.cfg"], [".git/b.cfg", "a/.b.cfg"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches(".git/**", [".git/config"], [])
        self.assert_matches("a*", ["a.b"], [])


class TestPatternValidation(unittest.TestCase):
    def test_rejects_malformed_patterns(self) -> None:
        bad = [
            "",
            "/abs",
            "a//b",
            "a/",
            "/",
            "../x",
            "a/../b",
            "a/..",
            "./a",
            "a/./b",
            "..",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[",
            "[]",
            "[!]",
            "a\\",
            "a\\/b",
            "[z-a]",
            "a\nb",
            "a\x00",
            "tab\there",
            "a\n",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)

    def test_rejects_non_string_patterns(self) -> None:
        for pattern in (None, 1, b"a", ["a"]):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestValidatePath(unittest.TestCase):
    def test_accepts_relative_paths(self) -> None:
        for path in ("a", "a/b.c", ".env", "dir with space/x", "...", "a/..b"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_traversal_and_malformed_paths(self) -> None:
        bad = ["", "/etc/passwd", "../a", "a/../../b", "a/..", ".", "./a", "a//b", "a/", "..\\x", "a\\b", "a\n", "a\x00b"]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)

    def test_rejects_non_strings(self) -> None:
        for path in (None, 3, b"a", ("a",)):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)

    def test_matching_validates_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "../secret")
        with self.assertRaises(PathGlobError):
            GlobMatcher.from_patterns(["**"]).matches("/abs")


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("a/*"), GlobRule("a/*"))
        self.assertEqual(GlobRule.parse("!a/*"), GlobRule("a/*", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = GlobRule.parse(r"\!keep")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!keep"))

    def test_rejects_malformed_rules(self) -> None:
        for text in ("!", "!!a", "!/abs", "!../x", None, 5):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)

    def test_rejects_non_bool_negated(self) -> None:
        for negated in (1, "yes", None):
            with self.subTest(negated=negated), self.assertRaises(PathGlobError):
                GlobRule("a", negated=negated)

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"


class TestGlobMatcher(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        matcher = GlobMatcher.from_patterns(["src/**", "!**/*.pyc", "src/keep.pyc"])
        self.assertTrue(matcher.matches("src/a.py"))
        self.assertFalse(matcher.matches("src/x/a.pyc"))
        self.assertTrue(matcher.matches("src/keep.pyc"))
        self.assertFalse(matcher.matches("docs/a.md"))

    def test_negation_only_and_empty_select_nothing(self) -> None:
        self.assertFalse(GlobMatcher.from_patterns(["!**"]).matches("a"))
        self.assertFalse(GlobMatcher().matches("a"))
        self.assertEqual(GlobMatcher().filter(["a", "b"]), ())

    def test_rejects_bad_rule_collections(self) -> None:
        for patterns in ("src/**", b"x", None, 3, ["ok", None], ["ok", "../x"]):
            with self.subTest(patterns=patterns), self.assertRaises(PathGlobError):
                GlobMatcher.from_patterns(patterns)
        for rules in ("a", ["a"], None):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                GlobMatcher(rules)

    def test_rules_are_normalized_to_tuple(self) -> None:
        matcher = GlobMatcher([GlobRule("a")])
        self.assertEqual(matcher.rules, (GlobRule("a"),))


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/pkg/c.py", "src/a-b.py", "src/x.pyc", "README.md", "src/a.py"]

    def test_filters_dedupes_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(["src/**/*.py"], self.PATHS),
            ("src/a-b.py", "src/a.py", "src/b.py", "src/pkg/c.py"),
        )

    def test_order_is_independent_of_input_order(self) -> None:
        patterns = ["**", "!src/x.pyc"]
        self.assertEqual(filter_paths(patterns, self.PATHS), filter_paths(patterns, reversed(self.PATHS)))

    def test_sorts_segment_by_segment(self) -> None:
        self.assertEqual(filter_paths(["**"], ["a-b", "a/b", "a.c", "B"]), ("B", "a/b", "a-b", "a.c"))
        self.assertLess(sort_key("a/b"), sort_key("a-b"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths([], []), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(filter_paths((p for p in ["*.md"]), (p for p in self.PATHS)), ("README.md",))

    def test_one_malformed_path_fails_whole_call(self) -> None:
        for bad in ("../etc/passwd", "", None, "/abs", "a//b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                filter_paths(["**"], ["ok.txt", bad])

    def test_rejects_bare_string_collections(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], "abc")
        with self.assertRaises(PathGlobError):
            filter_paths("**", ["abc"])


if __name__ == "__main__":
    unittest.main()
