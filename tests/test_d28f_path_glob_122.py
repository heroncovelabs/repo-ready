import dataclasses
import unittest

from repo_ready.d28f_path_glob_122 import (
    GlobError,
    GlobMatch,
    GlobRule,
    match_path,
    select_paths,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_pattern(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))
        self.assertFalse(match_path("src", "src/a.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))
        self.assertFalse(match_path("*", "src/a.py"))

    def test_question_mark_and_classes(self) -> None:
        self.assertTrue(match_path("f?.txt", "f1.txt"))
        self.assertFalse(match_path("f?.txt", "f12.txt"))
        self.assertTrue(match_path("[ab].txt", "b.txt"))
        self.assertFalse(match_path("[ab].txt", "c.txt"))
        self.assertTrue(match_path("[!ab].txt", "c.txt"))
        self.assertFalse(match_path("[!ab].txt", "a.txt"))
        self.assertTrue(match_path("[a-c]x", "bx"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("*.PY", "a.py"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_path("src/**/*.py", "src/a.py"))
        self.assertTrue(match_path("src/**/*.py", "src/x/y/z/a.py"))
        self.assertTrue(match_path("**", "a/b/c"))
        self.assertTrue(match_path("**/c", "c"))
        self.assertTrue(match_path("a/**", "a/b"))
        self.assertFalse(match_path("a/**/c", "a/b/d"))
        self.assertTrue(match_path("**/b/**/d", "x/b/c/d"))

    def test_trailing_recursive_matches_the_directory_itself(self) -> None:
        self.assertTrue(match_path("a/**", "a"))

    def test_hidden_names_need_explicit_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertFalse(match_path("**/a.py", ".git/a.py"))
        self.assertTrue(match_path(".git/**", ".git/hooks/pre-commit"))
        self.assertTrue(match_path("**/.env", "a/.env"))

    def test_unclosed_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("a[b", "a[b"))

    def test_many_recursive_segments_stay_fast(self) -> None:
        path = "/".join(["d"] * 40) + "/x"
        self.assertFalse(match_path("/".join(["**"] * 20) + "/y", path))
        self.assertTrue(match_path("/".join(["**"] * 20) + "/x", path))


class TestValidation(unittest.TestCase):
    def assert_rejected(self, pattern: object, path: object = "a") -> None:
        with self.assertRaises(GlobError):
            match_path(pattern, path)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))

    def test_rejects_non_string_and_empty(self) -> None:
        self.assert_rejected(None)
        self.assert_rejected(["a"])
        self.assert_rejected("")
        self.assert_rejected("a", None)
        self.assert_rejected("a", b"a")
        self.assert_rejected("a", "")

    def test_rejects_traversal_and_absolute(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/..", "/a", "./a", "a/./b"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)
                self.assert_rejected("**", bad)

    def test_rejects_empty_segments(self) -> None:
        for bad in ("a//b", "a/", "//"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)
                self.assert_rejected("**", bad)

    def test_rejects_backslash_and_nul(self) -> None:
        for bad in ("a\\b", "..\\x", "a\x00b"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)
                self.assert_rejected("**", bad)

    def test_rejects_partial_recursive_segment(self) -> None:
        for bad in ("a**", "**b", "a/***/b"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_rule_validation(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("../x")
        with self.assertRaises(GlobError):
            GlobRule("x", negated="yes")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule.parse(1)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule.parse("!")
        with self.assertRaises(GlobError):
            GlobRule.parse("!/etc")


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))

    def test_double_negation_is_not_special(self) -> None:
        rule = GlobRule.parse("!!a")
        self.assertEqual(rule, GlobRule("!a", negated=True))
        self.assertTrue(rule.matches("!a"))

    def test_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("a").pattern = "b"  # type: ignore[misc]


class TestSelectPaths(unittest.TestCase):
    PATHS = ("src/b.py", "src/a.py", "src/gen/c.py", "README.md", "src/a-b.py")

    def selected(self, rules: list, paths: tuple = PATHS) -> list[str]:
        return [match.path for match in select_paths(rules, paths)]

    def test_selects_sorted_by_segments(self) -> None:
        self.assertEqual(
            self.selected(["src/**/*.py"]),
            ["src/a-b.py", "src/a.py", "src/b.py", "src/gen/c.py"],
        )

    def test_sort_groups_directories(self) -> None:
        self.assertEqual(self.selected(["**"], ("a/b", "a-b", "a/a")), ["a/a", "a/b", "a-b"])

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            self.selected(["src/**/*.py", "!src/gen/**"]),
            ["src/a-b.py", "src/a.py", "src/b.py"],
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!src/*.py", "src/a.py"]
        self.assertEqual(self.selected(rules), ["src/a.py", "src/gen/c.py"])

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(self.selected(["!README.md"]), [])

    def test_reports_deciding_rule(self) -> None:
        rule = GlobRule("*.md")
        self.assertEqual(
            select_paths(["**", rule], ["README.md", "x.txt"]),
            (GlobMatch("README.md", rule), GlobMatch("x.txt", GlobRule("**"))),
        )

    def test_duplicates_reported_once(self) -> None:
        self.assertEqual(self.selected(["*"], ("b", "a", "b")), ["a", "b"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths([], []), ())

    def test_accepts_generators(self) -> None:
        rules = (r for r in ["*.md"])
        paths = (p for p in self.PATHS)
        self.assertEqual([m.path for m in select_paths(rules, paths)], ["README.md"])

    def test_deterministic_regardless_of_input_order(self) -> None:
        rules = ["**", "!src/gen/**"]
        forward = select_paths(rules, self.PATHS)
        self.assertEqual(forward, select_paths(rules, tuple(reversed(self.PATHS))))

    def test_rejects_single_string_arguments(self) -> None:
        with self.assertRaises(GlobError):
            select_paths("*.py", self.PATHS)
        with self.assertRaises(GlobError):
            select_paths(["*.py"], "a.py")

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([1], self.PATHS)  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["**"], ["ok", None])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["**"], ["ok", "../escape"])
        with self.assertRaises(GlobError):
            select_paths(["ok", "!../escape"], ["ok"])

    def test_invalid_path_rejected_even_without_rules(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([], ["/abs"])


if __name__ == "__main__":
    unittest.main()
