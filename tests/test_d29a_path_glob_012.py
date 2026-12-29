import dataclasses
import unittest

from repo_ready.d29a_path_glob_012 import (
    GlobError,
    GlobRule,
    filter_paths,
    match_pattern,
    match_rules,
    normalize_path,
    parse_rule,
)


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("  docs/./x  "), "docs/x")

    def test_rejects_traversal_and_absolute(self) -> None:
        for bad in ("../x", "src/../../x", "/etc/passwd", "C:\\x", "\\abs"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)

    def test_rejects_empty_and_root(self) -> None:
        for bad in ("", "   ", ".", "./"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(GlobError):
            normalize_path(None)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_normalizes_pattern(self) -> None:
        self.assertEqual(GlobRule("./src//*.py/").pattern, "src/*.py")

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("a").pattern = "b"  # type: ignore[misc]

    def test_rejects_bad_fields(self) -> None:
        cases = [
            {"pattern": ""},
            {"pattern": "   "},
            {"pattern": 3},
            {"pattern": "a\x00b"},
            {"pattern": "src\\*.py"},
            {"pattern": "/abs/*.py"},
            {"pattern": "../x"},
            {"pattern": "a/../b"},
            {"pattern": "."},
            {"pattern": "x", "negated": "yes"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(GlobError):
                GlobRule(**kwargs)  # type: ignore[arg-type]


class TestParseRule(unittest.TestCase):
    def test_plain_and_negated(self) -> None:
        self.assertEqual(parse_rule("src/**/*.py"), GlobRule("src/**/*.py", False))
        self.assertEqual(parse_rule("!docs/*.md"), GlobRule("docs/*.md", True))
        self.assertEqual(parse_rule("  !  build/x"), GlobRule("build/x", True))

    def test_rejects_invalid(self) -> None:
        for bad in ("", "!", "   ", "!../x", "/abs"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)
        with self.assertRaises(GlobError):
            parse_rule(7)  # type: ignore[arg-type]


class TestMatchPattern(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src/b.py"))
        self.assertFalse(match_pattern("src/a", "src/a.py"))

    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/a.txt"))
        self.assertTrue(match_pattern("*.md", "README.md"))

    def test_question_mark_and_classes(self) -> None:
        self.assertTrue(match_pattern("a?c", "abc"))
        self.assertFalse(match_pattern("a?c", "a/c"))
        self.assertTrue(match_pattern("src/[ab].py", "src/a.py"))
        self.assertFalse(match_pattern("src/[ab].py", "src/c.py"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_pattern("src/**", "src/a"))
        self.assertTrue(match_pattern("src/**", "src/a/b/c.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/c.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/a/b/c.py"))
        self.assertFalse(match_pattern("src/**/*.py", "tests/a/c.py"))
        self.assertTrue(match_pattern("**/test_*.py", "test_x.py"))
        self.assertTrue(match_pattern("**/test_*.py", "a/b/test_x.py"))
        self.assertFalse(match_pattern("**/test_*.py", "a/b/x.py"))

    def test_recursive_alone_matches_everything(self) -> None:
        self.assertTrue(match_pattern("**", "a"))
        self.assertTrue(match_pattern("**", "a/b/c"))

    def test_matches_are_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("SRC/*.py", "src/a.py"))
        self.assertFalse(match_pattern("*.PY", "a.py"))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(GlobError):
            match_pattern("", "a")
        with self.assertRaises(GlobError):
            match_pattern(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            match_pattern("a", "../a")


class TestMatchRules(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertFalse(match_rules([], "src/a.py"))

    def test_positive_rule_selects(self) -> None:
        self.assertTrue(match_rules(["src/**/*.py"], "src/x/a.py"))
        self.assertFalse(match_rules(["src/**/*.py"], "docs/a.md"))

    def test_negation_removes_earlier_match(self) -> None:
        rules = ["src/**/*.py", "!src/gen/**"]
        self.assertTrue(match_rules(rules, "src/core/a.py"))
        self.assertFalse(match_rules(rules, "src/gen/a.py"))

    def test_later_positive_rule_reincludes(self) -> None:
        rules = ["src/**", "!src/gen/**", "src/gen/keep.py"]
        self.assertFalse(match_rules(rules, "src/gen/a.py"))
        self.assertTrue(match_rules(rules, "src/gen/keep.py"))

    def test_negation_only_affects_prior_rules(self) -> None:
        self.assertFalse(match_rules(["!docs/*.md", "docs/*.md"], "docs/a.md") is False)
        self.assertFalse(match_rules(["docs/*.md", "!docs/*.md"], "docs/a.md"))

    def test_accepts_rule_objects_and_strings_mixed(self) -> None:
        rules = [GlobRule("src/**"), "!src/gen/**"]
        self.assertTrue(match_rules(rules, "src/a.py"))
        self.assertFalse(match_rules(rules, "src/gen/a.py"))

    def test_rejects_invalid_rule_collections(self) -> None:
        with self.assertRaises(GlobError):
            match_rules("src/**", "src/a.py")
        with self.assertRaises(GlobError):
            match_rules([3], "src/a.py")  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            match_rules(["src/**"], "../a.py")


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/gen/b.py", "src/a.py", "docs/x.md", "src/core/c.py", "src/a.py"]

    def test_filters_sorts_and_dedupes(self) -> None:
        result = filter_paths(["src/**/*.py", "!src/gen/**"], self.PATHS)
        self.assertEqual(result, ("src/a.py", "src/core/c.py"))

    def test_result_independent_of_order(self) -> None:
        forward = filter_paths(["src/**"], self.PATHS)
        backward = filter_paths(["src/**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            forward, ("src/a.py", "src/core/c.py", "src/gen/b.py")
        )

    def test_normalizes_input_paths(self) -> None:
        self.assertEqual(filter_paths(["src/*.py"], ["./src\\a.py"]), ("src/a.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths([], self.PATHS), ())

    def test_rejects_traversal_in_paths(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(["**"], ["src/a.py", "../etc/passwd"])

    def test_rejects_string_paths_collection_element_types(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(["**"], [None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
