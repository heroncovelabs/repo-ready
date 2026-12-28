import dataclasses
import unittest

from repo_ready.d28f_path_glob_082 import (
    GlobRule,
    PathGlobError,
    compile_rules,
    filter_paths,
    is_selected,
    match_path,
    parse_rule,
    sort_key,
)


class TestMatchPath(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))
        self.assertFalse(match_path("*", "a/b"))

    def test_question_mark_and_class(self) -> None:
        self.assertTrue(match_path("a?.txt", "ab.txt"))
        self.assertFalse(match_path("a?.txt", "a.txt"))
        self.assertTrue(match_path("[abc].py", "b.py"))
        self.assertFalse(match_path("[!abc].py", "b.py"))
        self.assertTrue(match_path("[!abc].py", "z.py"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("*.PY", "a.py"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/x/y/a.py"))
        self.assertFalse(match_path("src/**/a.py", "lib/a.py"))
        self.assertTrue(match_path("**", "any/depth/file"))
        self.assertTrue(match_path("**/*.py", "a.py"))
        self.assertTrue(match_path("src/**", "src/x/y"))
        self.assertFalse(match_path("src/**", "srcx/y"))

    def test_multiple_recursive_segments(self) -> None:
        self.assertTrue(match_path("**/a/**/b", "x/a/y/z/b"))
        self.assertFalse(match_path("**/a/**/b", "x/b/a"))
        deep = "/".join(["d"] * 40)
        self.assertFalse(match_path("**/**/**/**/x", deep))

    def test_rejects_negated_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("!a", "a")


class TestValidation(unittest.TestCase):
    def assert_invalid(self, pattern: object, path: object = "a") -> None:
        with self.assertRaises(PathGlobError) as ctx:
            match_path(pattern, path)  # type: ignore[arg-type]
        self.assertIsInstance(ctx.exception, ValueError)

    def test_malformed_patterns(self) -> None:
        for pattern in ("", "/abs", "a//b", "a/", "../a", "a/./b", "a\\b", "a\x00", "a**", "**b/c"):
            with self.subTest(pattern=pattern):
                self.assert_invalid(pattern)

    def test_non_string_pattern(self) -> None:
        self.assert_invalid(None)
        self.assert_invalid(b"a")

    def test_traversal_and_malformed_paths(self) -> None:
        for path in ("", "/etc/passwd", "../secret", "a/../b", "./a", "a//b", "a\\b", "a\x00b", 3):
            with self.subTest(path=path):
                self.assert_invalid("**", path)

    def test_glob_rule_validates_on_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a/../b")
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_bare_negation_is_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_single_string_rejected_as_iterable(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules("*.py")
        with self.assertRaises(PathGlobError):
            filter_paths(["*"], "a.py")

    def test_is_selected_rejects_non_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            is_selected(["*"], "a")  # type: ignore[list-item]


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("a/*"), GlobRule("a/*", negated=False))
        self.assertEqual(parse_rule("!a/*"), GlobRule("a/*", negated=True))
        self.assertEqual(parse_rule("!!a"), GlobRule("!a", negated=True))

    def test_rule_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_rule("a").negated = True  # type: ignore[misc]

    def test_rule_segments_and_matches(self) -> None:
        rule = GlobRule("src/**/*.py")
        self.assertEqual(rule.segments, ("src", "**", "*.py"))
        self.assertTrue(rule.matches("src/a/b.py"))

    def test_compile_rules_preserves_order(self) -> None:
        self.assertEqual(
            compile_rules(["*", "!b", "b"]),
            (GlobRule("*"), GlobRule("b", True), GlobRule("b")),
        )
        self.assertEqual(compile_rules([]), ())

    def test_last_matching_rule_wins(self) -> None:
        rules = compile_rules(["**/*.py", "!tests/**", "tests/keep.py"])
        self.assertTrue(is_selected(rules, "src/a.py"))
        self.assertFalse(is_selected(rules, "tests/test_a.py"))
        self.assertTrue(is_selected(rules, "tests/keep.py"))
        self.assertFalse(is_selected(rules, "README.md"))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertFalse(is_selected((), "a"))

    def test_only_negations_select_nothing(self) -> None:
        self.assertFalse(is_selected(compile_rules(["!a"]), "b"))


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/pkg/c.py", "src-x/d.py", "docs/x.md", "src/a.py"]

    def test_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py"], self.PATHS),
            ("src/a.py", "src/b.py", "src/pkg/c.py", "src-x/d.py"),
        )

    def test_segment_wise_sort(self) -> None:
        # Plain string sorting would put "src-x" before "src/" ("-" < "/").
        self.assertLess(sort_key("src/z"), sort_key("src-x/a"))
        self.assertEqual(sort_key("a/b"), ("a", "b"))

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/pkg/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        patterns = ["**", "!docs/**"]
        forward = filter_paths(patterns, self.PATHS)
        self.assertEqual(forward, filter_paths(patterns, reversed(self.PATHS)))
        self.assertEqual(forward, filter_paths(iter(patterns), iter(self.PATHS)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())

    def test_invalid_path_in_list_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["ok.txt", "../escape.txt"])

    def test_invalid_pattern_in_list_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**", "/abs"], ["ok.txt"])


if __name__ == "__main__":
    unittest.main()
