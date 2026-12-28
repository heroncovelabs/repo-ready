import dataclasses
import unittest

from repo_ready.d28f_path_glob_142 import (
    GlobMatcher,
    GlobRule,
    PathGlobError,
    filter_paths,
    glob_match,
    sort_paths,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            self.assertTrue(glob_match(pattern, path), f"{pattern!r} should match {path!r}")
        for path in non_matching:
            self.assertFalse(glob_match(pattern, path), f"{pattern!r} should not match {path!r}")

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src/b.py", "a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b_c.py"], ["src/pkg/a.py", "a.py"])
        self.assert_matches("*", ["a", "abc"], ["a/b"])
        self.assert_matches("a**b", ["ab", "axxb"], ["a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileX.txt"], ["file.txt", "file12.txt"])

    def test_bracket_sets_and_ranges(self) -> None:
        self.assert_matches("v[0-9].txt", ["v0.txt", "v9.txt"], ["va.txt", "v10.txt"])
        self.assert_matches("[abc]", ["a", "c"], ["d"])
        self.assert_matches("[!abc]", ["d", "z"], ["a"])
        self.assert_matches("[^abc]", ["d"], ["b"])
        self.assert_matches("[]x]", ["]", "x"], ["y"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])

    def test_unterminated_bracket_is_literal(self) -> None:
        self.assert_matches("a[b", ["a[b"], ["ab"])

    def test_escapes(self) -> None:
        self.assert_matches(r"a\*b", ["a*b"], ["axb"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])
        self.assert_matches(r"[\]]", ["]"], ["a"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).txt", ["a+b(c).txt"], ["aab(c).txt", "a+bc.txt"])

    def test_globstar_matches_zero_or_more_segments(self) -> None:
        self.assert_matches(
            "src/**/test_*.py", ["src/test_a.py", "src/x/y/test_b.py"], ["test_a.py", "src/a.py"]
        )
        self.assert_matches("**/*.md", ["README.md", "docs/a/b.md"], ["docs/a.txt"])
        self.assert_matches("**", ["a", "a/b/c"], [".hidden"])

    def test_trailing_globstar_requires_a_segment(self) -> None:
        self.assert_matches("src/**", ["src/a", "src/a/b"], ["src", "srcx/a"])

    def test_adjacent_globstars_collapse(self) -> None:
        self.assert_matches("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/x/c"])

    def test_globstar_only_as_whole_segment(self) -> None:
        self.assert_matches("a/x**/b", ["a/x/b", "a/xyz/b"], ["a/x/y/b"])

    def test_leading_dot_requires_explicit_match(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", [], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches(".*", [".env"], ["env"])
        self.assert_matches(r"\.env", [".env"], [])
        self.assert_matches("**/*.py", ["a/b.py"], [".git/b.py", "a/.b.py"])
        self.assert_matches("a/*.py", ["a/x.py"], ["a/.x.py"])

    def test_match_dotfiles_option(self) -> None:
        self.assertTrue(glob_match("*", ".env", match_dotfiles=True))
        self.assertTrue(glob_match("**/*.py", ".git/.b.py", match_dotfiles=True))
        self.assertFalse(glob_match("*", "a/.env", match_dotfiles=True))

    def test_case_sensitive(self) -> None:
        self.assertFalse(glob_match("*.PY", "a.py"))


class TestValidation(unittest.TestCase):
    def test_invalid_paths(self) -> None:
        bad = ["", "/abs", "a//b", "a/", "./a", "a/./b", "../a", "a/../b", "a/..", "a\\b", "a\x00b"]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                glob_match("*", path)

    def test_non_string_path(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                validate_path(value)

    def test_valid_path_returned_unchanged(self) -> None:
        self.assertEqual(validate_path("a/b..c/.d"), "a/b..c/.d")

    def test_invalid_patterns(self) -> None:
        bad = ["", "/abs/*", "a//*", "a/", "../*", "**/../x", "./*", r"\.\./x", "a\x00", "a\\", "[z-a]"]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                glob_match(pattern, "a")
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                GlobRule(pattern)

    def test_non_string_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match(None, "a")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestGlobRule(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = GlobRule.parse(r"\!x")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!x"))

    def test_bare_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule.parse("!")

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("*", negated=1)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("*").pattern = "x"  # type: ignore[misc]


class TestGlobMatcher(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "src/pkg/gen/x.py",
        "src/a.py",
        "tests/test_a.py",
        "src/pkg/a.py",
    ]

    def test_last_matching_rule_wins(self) -> None:
        matcher = GlobMatcher.from_patterns(["src/**/*.py", "!src/pkg/gen/**", "src/pkg/gen/x.py"])
        self.assertTrue(matcher.matches("src/pkg/gen/x.py"))
        matcher = GlobMatcher.from_patterns(["src/**/*.py", "!src/pkg/gen/**"])
        self.assertFalse(matcher.matches("src/pkg/gen/x.py"))
        self.assertTrue(matcher.matches("src/a.py"))

    def test_unmatched_paths_excluded(self) -> None:
        self.assertFalse(GlobMatcher.from_patterns(["*.md"]).matches("src/a.py"))
        self.assertFalse(GlobMatcher.from_patterns(["!*.md"]).matches("README.md"))

    def test_empty_rules_match_nothing(self) -> None:
        self.assertEqual(GlobMatcher().filter(self.PATHS), ())
        self.assertEqual(filter_paths([], self.PATHS), ())

    def test_filter_sorted_and_deduplicated(self) -> None:
        result = filter_paths(["**/*.py", "!src/pkg/gen/**"], self.PATHS)
        self.assertEqual(result, ("src/a.py", "src/pkg/a.py", "src/pkg/b.py", "tests/test_a.py"))
        self.assertEqual(result, filter_paths(["**/*.py", "!src/pkg/gen/**"], reversed(self.PATHS)))

    def test_filter_empty_paths(self) -> None:
        self.assertEqual(filter_paths(["**"], []), ())

    def test_filter_rejects_malformed_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["ok", "../escape"])
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["ok", 3])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], "abc")

    def test_from_patterns_rejects_bare_string(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobMatcher.from_patterns("*.py")

    def test_from_patterns_rejects_malformed_patterns(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobMatcher.from_patterns(["*.py", 5])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            GlobMatcher.from_patterns(["!../x"])

    def test_constructor_validation(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobMatcher(rules=[GlobRule("*")])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobMatcher(rules=("*",))  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobMatcher(match_dotfiles="yes")  # type: ignore[arg-type]

    def test_matches_validates_path(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobMatcher().matches("/etc/passwd")

    def test_match_dotfiles_propagates(self) -> None:
        paths = [".env", "a.txt"]
        self.assertEqual(filter_paths(["*"], paths), ("a.txt",))
        self.assertEqual(filter_paths(["*"], paths, match_dotfiles=True), (".env", "a.txt"))


class TestSortPaths(unittest.TestCase):
    def test_segment_wise_order(self) -> None:
        self.assertEqual(sort_paths(["a-b", "a/b", "a/a", "B", "a"]), ("B", "a", "a/a", "a/b", "a-b"))

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_rejects_string(self) -> None:
        with self.assertRaises(PathGlobError):
            sort_paths("a/b")


if __name__ == "__main__":
    unittest.main()
