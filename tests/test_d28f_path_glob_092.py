import dataclasses
import unittest

from repo_ready.d28f_path_glob_092 import (
    GlobError,
    GlobRule,
    filter_paths,
    match_segments,
    matches,
    normalize_path,
    normalize_pattern,
    parse_rule,
)


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("  docs/./x  "), "docs/x")

    def test_root_spellings(self) -> None:
        for root in (".", "./", "./."):
            self.assertEqual(normalize_path(root), ".")

    def test_rejects_invalid(self) -> None:
        for bad in ("", "   ", "/etc/passwd", "C:\\x", "../x", "src/../../x"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(GlobError):
            normalize_path(None)  # type: ignore[arg-type]


class TestNormalizePattern(unittest.TestCase):
    def test_normalizes(self) -> None:
        self.assertEqual(normalize_pattern("./src\\**//*.py"), "src/**/*.py")

    def test_rejects_invalid(self) -> None:
        cases = ["", "  ", "!src/*.py", "/abs/*.py", "../x", "src/../x", "./", "."]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_pattern(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(GlobError):
            normalize_pattern(3)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_defaults_and_normalizes(self) -> None:
        rule = GlobRule("./src/*.py")
        self.assertEqual(rule.pattern, "src/*.py")
        self.assertFalse(rule.negated)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("a").pattern = "b"  # type: ignore[misc]

    def test_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", False))
        self.assertEqual(parse_rule("!src/*.py"), GlobRule("src/*.py", True))
        self.assertEqual(parse_rule("  !docs/** "), GlobRule("docs/**", True))

    def test_parse_rule_rejects_bad_input(self) -> None:
        for bad in ("", "!", "!../x", "/abs"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)
        with self.assertRaises(GlobError):
            parse_rule(None)  # type: ignore[arg-type]


class TestMatches(unittest.TestCase):
    def test_single_star_stays_in_segment(self) -> None:
        self.assertTrue(matches("src/*.py", "src/a.py"))
        self.assertFalse(matches("src/*.py", "src/pkg/a.py"))
        self.assertFalse(matches("src/*.py", "src/a.txt"))

    def test_question_and_class(self) -> None:
        self.assertTrue(matches("a?.py", "ab.py"))
        self.assertFalse(matches("a?.py", "abc.py"))
        self.assertTrue(matches("src/[ab].py", "src/b.py"))
        self.assertFalse(matches("src/[ab].py", "src/c.py"))

    def test_recursive_zero_or_more(self) -> None:
        self.assertTrue(matches("src/**/*.py", "src/c.py"))
        self.assertTrue(matches("src/**/*.py", "src/a/b/c.py"))
        self.assertFalse(matches("src/**/*.py", "tests/c.py"))

    def test_leading_recursive(self) -> None:
        self.assertTrue(matches("**/test_*.py", "test_x.py"))
        self.assertTrue(matches("**/test_*.py", "tests/unit/test_x.py"))
        self.assertFalse(matches("**/test_*.py", "tests/x.py"))

    def test_trailing_recursive_matches_directory_and_below(self) -> None:
        self.assertTrue(matches("src/**", "src"))
        self.assertTrue(matches("src/**", "src/a/b"))
        self.assertFalse(matches("src/**", "docs/a"))

    def test_exact_path_no_subtree_grant(self) -> None:
        self.assertFalse(matches("src", "src/a.py"))
        self.assertTrue(matches("src", "src"))

    def test_root(self) -> None:
        self.assertTrue(matches("**", "."))
        self.assertFalse(matches("*", "."))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(GlobError):
            matches("src/*", "../x")
        with self.assertRaises(GlobError):
            matches("!src/*", "src/a")


class TestMatchSegments(unittest.TestCase):
    def test_empty_pattern_matches_only_empty(self) -> None:
        self.assertTrue(match_segments((), ()))
        self.assertFalse(match_segments((), ("a",)))

    def test_recursive_alone_matches_anything(self) -> None:
        self.assertTrue(match_segments(("**",), ()))
        self.assertTrue(match_segments(("**",), ("a", "b", "c")))


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/app.py",
        "src/pkg/core.py",
        "src/pkg/core_test.py",
        "src/notes.md",
        "tests/test_app.py",
        "README.md",
    ]

    def test_positive_rules_union_sorted(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["src/**/*.py", "*.md"]),
            ("README.md", "src/app.py", "src/pkg/core.py", "src/pkg/core_test.py"),
        )

    def test_negation_removes_earlier_matches(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["src/**", "!src/pkg/**"]),
            ("src/app.py", "src/notes.md"),
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["!src/**", "src/**/*.py"]),
            ("src/app.py", "src/pkg/core.py", "src/pkg/core_test.py"),
        )

    def test_glob_rule_objects_accepted(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, [GlobRule("tests/*.py"), GlobRule("tests/*", True)]),
            (),
        )

    def test_order_and_duplicates_do_not_matter(self) -> None:
        forward = filter_paths(self.PATHS, ["src/**/*.py"])
        reverse = filter_paths(list(reversed(self.PATHS)) + self.PATHS, ["src/**/*.py"])
        self.assertEqual(forward, reverse)

    def test_no_match_returns_empty_tuple(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["docs/*"]), ())

    def test_empty_paths_returns_empty_tuple(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())

    def test_root_path_included_by_double_star(self) -> None:
        self.assertEqual(filter_paths([".", "a"], ["**"]), (".", "a"))

    def test_normalizes_candidate_paths(self) -> None:
        self.assertEqual(filter_paths(["./src\\a.py"], ["src/*.py"]), ("src/a.py",))

    def test_rejects_missing_positive_rule(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(self.PATHS, [])
        with self.assertRaises(GlobError):
            filter_paths(self.PATHS, ["!src/**"])

    def test_rejects_bad_paths(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(["../etc"], ["**"])
        with self.assertRaises(GlobError):
            filter_paths(["/abs"], ["**"])
        with self.assertRaises(GlobError):
            filter_paths(["", "a"], ["**"])
        with self.assertRaises(GlobError):
            filter_paths([3], ["**"])  # type: ignore[list-item]

    def test_rejects_string_paths_argument(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths("src/a.py", ["**"])

    def test_rejects_bad_rules(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(self.PATHS, [3])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            filter_paths(self.PATHS, ["../x"])

    def test_negation_matching_nothing_keeps_result(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["src/app.py", "!docs/**"]),
            ("src/app.py",),
        )

    def test_negation_of_first_rule_yields_only_later_positives(self) -> None:
        self.assertEqual(
            filter_paths(["a/x.py", "b/y.py"], ["a/*.py", "!a/*.py", "b/*.py"]),
            ("b/y.py",),
        )

    def test_segment_with_double_dots_is_not_traversal(self) -> None:
        self.assertEqual(normalize_path("src/..hidden/a.py"), "src/..hidden/a.py")
        self.assertEqual(filter_paths(["..cfg"], ["..*"]), ("..cfg",))

    def test_pattern_that_normalizes_to_nothing_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!./")

    def test_last_item_of_paths_is_checked(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(["a.py", "b.py", "../c"], ["**"])


if __name__ == "__main__":
    unittest.main()
