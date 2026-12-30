import dataclasses
import unittest

from repo_ready.d30a_path_glob_002 import (
    GlobError,
    GlobRule,
    GlobTraversalError,
    match_path,
    normalize_path,
    parse_rule,
    select_paths,
)


class MatchPathTests(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))

    def test_character_class_and_complement(self) -> None:
        self.assertTrue(match_path("file[12].txt", "file2.txt"))
        self.assertFalse(match_path("file[12].txt", "file3.txt"))
        self.assertTrue(match_path("file[!12].txt", "file3.txt"))
        self.assertFalse(match_path("file[!12].txt", "file1.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/a.py"))
        self.assertTrue(match_path("**/a.py", "a.py"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/x/y.py"))
        self.assertTrue(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "other/x.py"))

    def test_lone_double_star_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_does_not_match_hidden_segments(self) -> None:
        self.assertFalse(match_path("**/x.yml", ".github/x.yml"))
        self.assertFalse(match_path("**/*.yml", "a/.hidden/x.yml"))

    def test_wildcards_do_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_negated_pattern_rejected_by_match_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("!src/**", "src/a.py")

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            match_path("*", ["a"])  # type: ignore[arg-type]

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]


class ParseRuleTests(unittest.TestCase):
    def test_plain_pattern(self) -> None:
        rule = parse_rule("src/**/*.py")
        self.assertEqual(rule, GlobRule("src/**/*.py", False, ("src", "**", "*.py")))

    def test_negated_pattern(self) -> None:
        rule = parse_rule("!docs/*.md")
        self.assertTrue(rule.negated)
        self.assertEqual(rule.segments, ("docs", "*.md"))

    def test_only_bang_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")

    def test_non_str_rejected(self) -> None:
        for bad in (None, 3, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_rule(bad)  # type: ignore[arg-type]

    def test_nul_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("a\0b")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobTraversalError):
            parse_rule("/etc/*")

    def test_traversal_pattern_rejected(self) -> None:
        with self.assertRaises(GlobTraversalError):
            parse_rule("src/../../etc")

    def test_empty_segment_rejected(self) -> None:
        for bad in ("src//a", "src/", "/"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("src/./a")

    def test_partial_double_star_rejected(self) -> None:
        for bad in ("a**b", "**x", "x**"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_unclosed_bracket_rejected(self) -> None:
        for bad in ("a[bc", "[", "x[!"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_rule_constructor_validates_types(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", "yes", ("a",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", False, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", False, ("a", 1))  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("", False, ())


class NormalizePathTests(unittest.TestCase):
    def test_returns_segments(self) -> None:
        self.assertEqual(normalize_path("a/b/c.txt"), ("a", "b", "c.txt"))

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_path("README"), ("README",))

    def test_empty_rejected(self) -> None:
        with self.assertRaises(GlobError):
            normalize_path("")

    def test_non_str_rejected(self) -> None:
        for bad in (None, 0, False, ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_absolute_rejected(self) -> None:
        with self.assertRaises(GlobTraversalError):
            normalize_path("/etc/passwd")

    def test_parent_segment_rejected(self) -> None:
        for bad in ("..", "a/../b", "a/.."):
            with self.subTest(bad=bad), self.assertRaises(GlobTraversalError):
                normalize_path(bad)

    def test_empty_and_dot_segments_rejected(self) -> None:
        for bad in ("a//b", "a/", "./a", "a/."):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)

    def test_traversal_error_is_glob_error(self) -> None:
        self.assertTrue(issubclass(GlobTraversalError, GlobError))
        self.assertTrue(issubclass(GlobError, ValueError))


class SelectPathsTests(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/x.md", "src/gen/g.py", "README.md"]

    def test_empty_patterns_select_nothing(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            select_paths(["src/*.py", "src/*.py"], ["src/b.py", "src/a.py", "src/b.py"]),
            ("src/a.py", "src/b.py"),
        )

    def test_sort_is_codepoint_order(self) -> None:
        self.assertEqual(
            select_paths(["*"], ["b", "B", "a", "_"]),
            ("B", "_", "a", "b"),
        )

    def test_negation_removes_matches(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "!src/gen/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_last_matching_pattern_wins(self) -> None:
        self.assertEqual(
            select_paths(
                ["src/**", "!src/gen/**", "src/gen/keep.py"],
                ["src/a.py", "src/gen/g.py", "src/gen/keep.py"],
            ),
            ("src/a.py", "src/gen/keep.py"),
        )

    def test_reincluding_after_negation(self) -> None:
        self.assertEqual(
            select_paths(["**", "!src/**", "src/a.py"], ["src/a.py", "src/b.py"]),
            ("src/a.py",),
        )

    def test_leading_negation_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!src/**"], self.PATHS), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(
            select_paths((p for p in ["*.md"]), (p for p in self.PATHS)),
            ("README.md",),
        )

    def test_unmatched_paths_dropped(self) -> None:
        self.assertEqual(select_paths(["docs/*"], ["src/a.py"]), ())

    def test_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("src/**", self.PATHS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], "src/a.py")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, self.PATHS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], 5)  # type: ignore[arg-type]

    def test_bad_pattern_element_rejected_even_without_paths(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**", None], [])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["a//b"], [])

    def test_bad_path_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], ["a.py", ["b.py"]])  # type: ignore[list-item]
        with self.assertRaises(GlobTraversalError):
            select_paths(["**"], ["a.py", "../secret"])
        with self.assertRaises(GlobError):
            select_paths(["**"], [""])

    def test_traversal_path_rejected_even_when_unmatched(self) -> None:
        with self.assertRaises(GlobTraversalError):
            select_paths(["docs/*"], ["/etc/passwd"])

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["**"], ["a\0b"])


if __name__ == "__main__":
    unittest.main()
