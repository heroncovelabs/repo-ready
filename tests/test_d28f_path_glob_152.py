import unittest

from repo_ready.d28f_path_glob_152 import (
    GlobRule,
    PathGlobError,
    filter_paths,
    match_path,
    normalize_path,
    sort_paths,
)


class TestMatchPath(unittest.TestCase):
    def test_wildcards_stay_within_a_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))
        self.assertTrue(match_path("src/?.py", "src/a.py"))
        self.assertFalse(match_path("src/?.py", "src/ab.py"))
        self.assertTrue(match_path("*", "README"))
        self.assertFalse(match_path("*", "docs/README"))

    def test_bracket_expressions(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "filex.txt"))
        self.assertTrue(match_path("file[!0-9].txt", "filex.txt"))
        self.assertFalse(match_path("file[^0-9].txt", "file7.txt"))
        self.assertTrue(match_path("[]x]", "]"))
        self.assertTrue(match_path("[a-]", "-"))

    def test_escapes_match_literally(self) -> None:
        self.assertTrue(match_path(r"a\*b", "a*b"))
        self.assertFalse(match_path(r"a\*b", "axb"))
        self.assertTrue(match_path(r"\[x]", "[x]"))

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_path("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/a/b/c/test_a.py"))
        self.assertFalse(match_path("src/**/test_*.py", "lib/test_a.py"))
        self.assertTrue(match_path("**", "a/b/c"))
        self.assertTrue(match_path("docs/**", "docs/x/y.md"))
        self.assertFalse(match_path("docs/**/x", "docs"))
        self.assertTrue(match_path("**/a/**/b", "a/b"))

    def test_hidden_segments_need_literal_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(r"\.env", ".env"))
        self.assertFalse(match_path("**/config", ".git/config"))
        self.assertTrue(match_path(".git/**", ".git/hooks/pre-commit"))
        self.assertFalse(match_path("[.]env", ".env"))

    def test_normalizes_redundant_separators(self) -> None:
        self.assertTrue(match_path("./src//*.py/", "src/./a.py"))

    def test_rejects_invalid_patterns(self) -> None:
        bad = ["", "   ", "/abs/*", "../x", "a/../b", "a**", "**b/c", "[abc", "[z-a]", "x\\", "a\0b", ".", 3, None]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                match_path(pattern, "a")

    def test_rejects_invalid_paths(self) -> None:
        bad = ["", "/etc/passwd", "../secret", "a/../../b", "a\\b", "a\0b", "./", b"a", None]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                match_path("*", path)

    def test_error_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("..")


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("!build/**"), GlobRule("build/**", negated=True))
        self.assertEqual(GlobRule.parse("src/*"), GlobRule("src/*"))
        self.assertEqual(GlobRule.parse(r"\!keep").negated, False)
        self.assertTrue(GlobRule.parse(r"\!keep").matches("!keep"))

    def test_pattern_is_normalized(self) -> None:
        self.assertEqual(GlobRule("./a//b/").pattern, "a/b")
        self.assertEqual(GlobRule("./a//b/"), GlobRule("a/b"))

    def test_rejects_bad_fields(self) -> None:
        for kwargs in ({"pattern": ""}, {"pattern": "a", "negated": 1}, {"pattern": ["a"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(PathGlobError):
                GlobRule(**kwargs)
        with self.assertRaises(PathGlobError):
            GlobRule.parse("!")
        with self.assertRaises(PathGlobError):
            GlobRule.parse(None)

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"


class TestNormalizeAndSort(unittest.TestCase):
    def test_normalize_path(self) -> None:
        self.assertEqual(normalize_path("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_path("x"), "x")

    def test_sort_is_segment_wise_and_deduplicated(self) -> None:
        paths = ["b.py", "a/z.py", "a-b.py", "./a/z.py", "a/b/c.py", "A.py"]
        self.assertEqual(sort_paths(paths), ("A.py", "a/b/c.py", "a/z.py", "a-b.py", "b.py"))
        self.assertEqual(sort_paths(reversed(paths)), sort_paths(paths))

    def test_sort_empty_and_invalid(self) -> None:
        self.assertEqual(sort_paths([]), ())
        for paths in ("abc", ["ok", 1], ["ok", "../no"]):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                sort_paths(paths)


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/app/main.py",
        "src/app/test_main.py",
        "build/out.py",
        "README.md",
        "src/app/vendor/lib.py",
        ".github/ci.yml",
    ]

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!**/vendor/**", "!build/**", "build/out.py"]
        self.assertEqual(
            filter_paths(rules, self.PATHS),
            ("build/out.py", "src/app/main.py", "src/app/test_main.py"),
        )

    def test_accepts_rule_objects(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("**/test_*", negated=True)]
        self.assertEqual(filter_paths(rules, self.PATHS), ("src/app/main.py", "src/app/vendor/lib.py"))

    def test_output_is_deterministic(self) -> None:
        rules = ["**", ".github/**"]
        forward = filter_paths(rules, self.PATHS)
        self.assertEqual(forward, filter_paths(rules, list(reversed(self.PATHS)) + self.PATHS))
        self.assertEqual(forward, sort_paths(self.PATHS))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths(["!**"], self.PATHS), ())

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ("**", self.PATHS),
            (["**"], "src/a.py"),
            ([3], self.PATHS),
            (["[oops"], self.PATHS),
            (["**"], ["ok.py", None]),
            (["**"], ["../escape.py"]),
            (["**"], ["/abs.py"]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(PathGlobError):
                filter_paths(rules, paths)


if __name__ == "__main__":
    unittest.main()
