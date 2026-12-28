import dataclasses
import unittest

from repo_ready.d28f_path_glob_232 import (
    GlobRule,
    PathGlobError,
    match_path,
    normalize_path,
    parse_rules,
    select_paths,
)

TREE = [
    "src/pkg/__init__.py",
    "src/pkg/core.py",
    "src/pkg/sub/deep.py",
    "src/pkg/sub/data.json",
    "tests/test_core.py",
    "README.md",
    "setup.py",
]


class TestNormalizePath(unittest.TestCase):
    def test_canonicalizes_dots_and_slashes(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("a/./b"), "a/b")
        self.assertEqual(normalize_path("x"), "x")

    def test_rejects_invalid_paths(self) -> None:
        bad = ["", ".", "./", "//", "/etc/passwd", "..", "../x", "a/../b", "a\\b", "a\x00b"]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                normalize_path(value)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 3, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                normalize_path(value)  # type: ignore[arg-type]


class TestMatchPath(unittest.TestCase):
    def test_single_segment_wildcards(self) -> None:
        self.assertTrue(match_path("*.py", "setup.py"))
        self.assertTrue(match_path("src/*/core.py", "src/pkg/core.py"))
        self.assertTrue(match_path("file?.txt", "file1.txt"))
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[!0-9].txt", "file7.txt"))

    def test_wildcards_do_not_cross_slash(self) -> None:
        self.assertFalse(match_path("*.py", "src/a.py"))
        self.assertFalse(match_path("src/?", "src/a/b"))
        self.assertFalse(match_path("src/*", "src/a/b.py"))

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_path("**/*.py", "a.py"))
        self.assertTrue(match_path("**/*.py", "a/b/c.py"))
        self.assertTrue(match_path("src/**/deep.py", "src/deep.py"))
        self.assertTrue(match_path("src/**/deep.py", "src/pkg/sub/deep.py"))
        self.assertTrue(match_path("src/**", "src/pkg/sub/deep.py"))
        self.assertTrue(match_path("**", "anything/at/all"))
        self.assertTrue(match_path("a/**/b/**/c", "a/x/b/y/z/c"))
        self.assertFalse(match_path("src/**/deep.py", "lib/deep.py"))
        self.assertFalse(match_path("a/**/b", "a/x/c"))

    def test_is_case_sensitive_and_exact(self) -> None:
        self.assertFalse(match_path("*.PY", "a.py"))
        self.assertFalse(match_path("src", "src/a.py"))
        self.assertTrue(match_path("./src/", "src"))

    def test_dotfiles_match_wildcards(self) -> None:
        self.assertTrue(match_path("*", ".env"))

    def test_pathological_pattern_is_fast(self) -> None:
        pattern = "/".join(["**"] * 20 + ["z"])
        path = "/".join(["a"] * 40)
        self.assertFalse(match_path(pattern, path))

    def test_rejects_invalid_patterns(self) -> None:
        bad = ["", "/abs/*", "../*", "src/**/../x", "a**", "**b/c", "a\\*", "x\x00"]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                match_path(pattern, "a")

    def test_rejects_traversal_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "src/../../etc/passwd")


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py"))
        self.assertEqual(str(GlobRule.parse("!./a//b")), "!a/b")

    def test_pattern_is_normalized_and_frozen(self) -> None:
        rule = GlobRule("./src//**/")
        self.assertEqual(rule.pattern, "src/**")
        self.assertEqual(rule.segments, ("src", "**"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]

    def test_rejects_bad_rules(self) -> None:
        for text in ("!", "!/abs", "!../x", None, 5):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]


class TestParseRules(unittest.TestCase):
    def test_mixes_strings_and_rules(self) -> None:
        rule = GlobRule("b")
        self.assertEqual(parse_rules(["a", rule, "!c"]), (GlobRule("a"), rule, GlobRule("c", True)))
        self.assertEqual(parse_rules([]), ())

    def test_rejects_malformed_collections(self) -> None:
        for rules in ("*.py", 3, None, ["ok", 7]):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                parse_rules(rules)  # type: ignore[arg-type]


class TestSelectPaths(unittest.TestCase):
    def test_selects_and_sorts_by_segment(self) -> None:
        self.assertEqual(
            select_paths(TREE, ["**/*.py"]),
            (
                "setup.py",
                "src/pkg/__init__.py",
                "src/pkg/core.py",
                "src/pkg/sub/deep.py",
                "tests/test_core.py",
            ),
        )

    def test_segment_sort_differs_from_plain_string_sort(self) -> None:
        paths = ["a-b/x", "a/b/x"]
        self.assertEqual(select_paths(paths, ["**"]), ("a/b/x", "a-b/x"))

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/pkg/sub/**", "src/pkg/sub/deep.py"]
        self.assertEqual(
            select_paths(TREE, rules),
            ("src/pkg/__init__.py", "src/pkg/core.py", "src/pkg/sub/deep.py"),
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(TREE, ["!*.md"]), ())

    def test_negation_before_include_is_overridden(self) -> None:
        self.assertEqual(select_paths(["a.py"], ["!a.py", "*.py"]), ("a.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(TREE, []), ())

    def test_deterministic_and_deduplicated(self) -> None:
        shuffled = list(reversed(TREE)) + ["./setup.py", "setup.py"]
        self.assertEqual(select_paths(shuffled, ["**"]), select_paths(TREE, ["**"]))
        self.assertEqual(select_paths(shuffled, ["*.py"]), ("setup.py",))

    def test_accepts_generators(self) -> None:
        self.assertEqual(
            select_paths((p for p in TREE), (r for r in ["*.md"])), ("README.md",)
        )

    def test_rejects_malformed_paths(self) -> None:
        cases = ["setup.py", None, 3, ["ok.py", None], ["../escape.py"], ["/abs.py"]]
        for paths in cases:
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                select_paths(paths, ["**"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
