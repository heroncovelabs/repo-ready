import unittest

from repo_ready.d28f_path_glob_052 import (
    GlobPattern,
    GlobRule,
    PathGlobError,
    is_selected,
    match,
    normalize_path,
    parse_rules,
    select_paths,
)


class TestNormalizePath(unittest.TestCase):
    def test_collapses_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_path("file.txt"), "file.txt")

    def test_rejects_invalid_paths(self) -> None:
        for path in ("", "  ", ".", "./", "/etc/passwd", "a/../b", "..", "a\x00b", None, 3, b"a"):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                normalize_path(path)


class TestMatch(unittest.TestCase):
    def test_wildcards_stay_within_a_segment(self) -> None:
        self.assertTrue(match("*.py", "a.py"))
        self.assertFalse(match("*.py", "src/a.py"))
        self.assertTrue(match("src/?.py", "src/a.py"))
        self.assertFalse(match("src/?.py", "src/ab.py"))
        self.assertTrue(match("src/[ab].py", "src/b.py"))
        self.assertFalse(match("src/[!ab].py", "src/b.py"))
        self.assertTrue(match("src/[!ab].py", "src/c.py"))

    def test_literal_pattern_is_exact_and_case_sensitive(self) -> None:
        self.assertTrue(match("src/A.py", "src/A.py"))
        self.assertFalse(match("src/A.py", "src/a.py"))
        self.assertFalse(match("src", "src/a.py"))

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match("**/*.py", "a.py"))
        self.assertTrue(match("**/*.py", "x/y/z/a.py"))
        self.assertTrue(match("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertFalse(match("src/**/test_*.py", "lib/test_a.py"))
        self.assertTrue(match("src/**", "src/a/b"))
        self.assertTrue(match("**", "a/b/c"))
        self.assertTrue(match("a/**/**/b", "a/b"))

    def test_hidden_names_need_explicit_dot(self) -> None:
        self.assertFalse(match("*", ".env"))
        self.assertFalse(match("?env", ".env"))
        self.assertTrue(match(".*", ".env"))
        self.assertFalse(match("**/*.py", ".git/hooks/a.py"))
        self.assertTrue(match(".git/**/*.py", ".git/hooks/a.py"))

    def test_normalizes_both_sides(self) -> None:
        self.assertTrue(match("./src//*.py", "src/./a.py/"))

    def test_rejects_invalid_patterns(self) -> None:
        for pattern in ("", "/abs/*", "../*", "a/**b", "**x/a", "a\x00", None, 1):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                match(pattern, "a")

    def test_rejects_traversal_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match("**", "src/../../etc/passwd")

    def test_pattern_dataclass(self) -> None:
        glob = GlobPattern("./src/*.py")
        self.assertEqual(glob.segments, ("src", "*.py"))
        self.assertEqual(glob, GlobPattern("./src/*.py"))
        self.assertTrue(glob.matches("src/x.py"))

    def test_many_double_stars_stay_fast(self) -> None:
        pattern = "/".join(["**"] * 20) + "/z"
        self.assertFalse(match(pattern, "/".join(["a"] * 40)))


class TestRules(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule(GlobPattern("*.py")))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule(GlobPattern("*.py"), negated=True))

    def test_parse_rules_preserves_order(self) -> None:
        rules = parse_rules(["a", "!b"])
        self.assertEqual([(r.glob.pattern, r.negated) for r in rules], [("a", False), ("b", True)])
        self.assertEqual(parse_rules([]), ())

    def test_rejects_malformed_rules(self) -> None:
        for rules in (["!"], [""], ["!/abs"], ["!../x"], [None], "a"):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                parse_rules(rules)
        with self.assertRaises(PathGlobError):
            GlobRule("*.py")
        with self.assertRaises(PathGlobError):
            GlobRule(GlobPattern("*.py"), negated=1)

    def test_last_matching_rule_wins(self) -> None:
        rules = parse_rules(["**/*.py", "!tests/**", "tests/keep.py"])
        self.assertTrue(is_selected(rules, "src/a.py"))
        self.assertFalse(is_selected(rules, "tests/test_a.py"))
        self.assertTrue(is_selected(rules, "tests/keep.py"))
        self.assertFalse(is_selected(rules, "README.md"))

    def test_no_rules_or_only_negations_select_nothing(self) -> None:
        self.assertFalse(is_selected((), "a.py"))
        self.assertFalse(is_selected(parse_rules(["!*.py"]), "a.py"))

    def test_is_selected_rejects_non_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            is_selected(["*.py"], "a.py")


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "a-b.py", "a/b.py", "tests/test_x.py", "docs/x.md", "./src/a.py"]

    def test_filters_dedupes_and_sorts(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py", "!tests/**"], self.PATHS),
            ("a/b.py", "a-b.py", "src/a.py", "src/b.py"),
        )

    def test_order_is_independent_of_input_order(self) -> None:
        rules = ["**"]
        self.assertEqual(select_paths(rules, self.PATHS), select_paths(rules, list(reversed(self.PATHS))))
        self.assertEqual(select_paths(iter(rules), iter(self.PATHS)), select_paths(rules, self.PATHS))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths([], []), ())

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["**"], ["ok.py", "../escape.py"]),
            (["**"], ["/abs.py"]),
            (["**"], ["ok.py", None]),
            (["**"], ["ok.py", ""]),
            (["**"], "ok.py"),
            (["!"], ["ok.py"]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(PathGlobError):
                select_paths(rules, paths)


if __name__ == "__main__":
    unittest.main()
