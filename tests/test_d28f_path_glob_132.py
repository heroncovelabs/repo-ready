import dataclasses
import unittest

from repo_ready.d28f_path_glob_132 import (
    GlobError,
    GlobRule,
    compile_rules,
    filter_paths,
    is_selected,
    match_path,
    normalize_path,
    normalize_pattern,
    sort_paths,
)

UNSAFE = ("", "/etc/passwd", "a\\b", "a\x00b", "../x", "src/../x", ".", "./", "//")


class TestNormalizePath(unittest.TestCase):
    def test_drops_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py/"), "src/pkg/a.py")
        self.assertEqual(normalize_path("a"), "a")

    def test_keeps_dotfiles_and_spaces(self) -> None:
        self.assertEqual(normalize_path(".github/ci.yml"), ".github/ci.yml")
        self.assertEqual(normalize_path("  a b "), "  a b ")

    def test_rejects_unsafe_paths(self) -> None:
        for bad in UNSAFE:
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 3, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestNormalizePattern(unittest.TestCase):
    def test_collapses_repeated_recursive_segments(self) -> None:
        self.assertEqual(normalize_pattern("./src/**/**/*.py"), "src/**/*.py")

    def test_accepts_valid_character_classes(self) -> None:
        for pattern in ("[abc]", "[!abc]", "[]]", "[!]]", "x[a-z]y", "]"):
            with self.subTest(pattern=pattern):
                self.assertEqual(normalize_pattern(pattern), pattern)

    def test_rejects_malformed_patterns(self) -> None:
        bad = ["a**", "**b", "src/a**b/c", "[abc", "[]", "[!]", "x/[a-", "/src/*", "../*", "a\\*", ""]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                normalize_pattern(pattern)


class TestMatchPath(unittest.TestCase):
    def test_single_segment_wildcards(self) -> None:
        self.assertTrue(match_path("*.py", "a.py"))
        self.assertTrue(match_path("?.py", "a.py"))
        self.assertFalse(match_path("?.py", "ab.py"))
        self.assertTrue(match_path("[ab].py", "b.py"))
        self.assertFalse(match_path("[!ab].py", "b.py"))
        self.assertTrue(match_path("[!ab].py", "c.py"))

    def test_wildcards_do_not_cross_separators(self) -> None:
        self.assertFalse(match_path("*.py", "src/a.py"))
        self.assertFalse(match_path("src/*", "src/pkg/a.py"))
        self.assertFalse(match_path("src?a.py", "src/a.py"))

    def test_recursive_segment(self) -> None:
        self.assertTrue(match_path("**/*.py", "a.py"))
        self.assertTrue(match_path("**/*.py", "src/pkg/a.py"))
        self.assertTrue(match_path("src/**", "src/pkg/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_path("src/**/a.py", "lib/x/a.py"))
        self.assertTrue(match_path("**", "anything/at/all"))

    def test_src_recursive_does_not_match_bare_directory_sibling(self) -> None:
        self.assertTrue(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "srcx/a"))

    def test_leading_dot_must_match_explicitly(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertFalse(match_path("**/*.yml", ".github/ci.yml"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("*.PY", "a.py"))

    def test_literal_and_normalized_inputs(self) -> None:
        self.assertTrue(match_path("./src//a.py", "src/./a.py"))
        self.assertFalse(match_path("src/a.py", "src/a.pyc"))

    def test_many_recursive_segments_stay_fast(self) -> None:
        pattern = "/".join(["**", "a"] * 10) + "/b"
        path = "/".join(["a"] * 40)
        self.assertFalse(match_path(pattern, path))
        self.assertTrue(match_path(pattern, path + "/b"))

    def test_rejects_invalid_inputs(self) -> None:
        for pattern, path in (("../*", "a"), ("*", "../a"), ("[a", "a"), ("*", "/a"), (3, "a"), ("*", None)):
            with self.subTest(pattern=pattern, path=path), self.assertRaises(GlobError):
                match_path(pattern, path)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_parse_positive_and_negated(self) -> None:
        self.assertEqual(GlobRule.parse("src/*.py"), GlobRule("src/*.py"))
        self.assertEqual(GlobRule.parse("!./src//*.py"), GlobRule("src/*.py", negated=True))

    def test_is_frozen_and_normalized(self) -> None:
        rule = GlobRule("./a/**/**")
        self.assertEqual(rule.pattern, "a/**")
        self.assertEqual(rule.segments, ("a", "**"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_rejects_malformed_rules(self) -> None:
        for text in ("!", "!/a", "!../a", "", None, 7):
            with self.subTest(text=text), self.assertRaises(GlobError):
                GlobRule.parse(text)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]


class TestCompileRules(unittest.TestCase):
    def test_preserves_order(self) -> None:
        self.assertEqual(
            compile_rules(["**", "!*.tmp", "keep.tmp"]),
            (GlobRule("**"), GlobRule("*.tmp", negated=True), GlobRule("keep.tmp")),
        )

    def test_empty_rules(self) -> None:
        self.assertEqual(compile_rules([]), ())
        self.assertEqual(compile_rules(iter(())), ())

    def test_rejects_bare_strings_and_non_iterables(self) -> None:
        for rules in ("*.py", b"*.py", None, 5):
            with self.subTest(rules=rules), self.assertRaises(GlobError):
                compile_rules(rules)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        for rules in (["*.py", None], ["*.py", ""], ["[x"]):
            with self.subTest(rules=rules), self.assertRaises(GlobError):
                compile_rules(rules)  # type: ignore[arg-type]


class TestSortPaths(unittest.TestCase):
    def test_sorts_segment_by_segment_and_dedupes(self) -> None:
        paths = ["a-b", "a/b", "./a/b", "B", "a", "a/a/z"]
        self.assertEqual(sort_paths(paths), ("B", "a", "a/a/z", "a/b", "a-b"))

    def test_is_order_independent(self) -> None:
        paths = ["z/1", "a/2", "m", "a/10"]
        self.assertEqual(sort_paths(paths), sort_paths(reversed(paths)))

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(sort_paths([]), ())
        for paths in ("abc", ["ok", 1], ["ok", "../no"]):
            with self.subTest(paths=paths), self.assertRaises(GlobError):
                sort_paths(paths)  # type: ignore[arg-type]


class TestIsSelected(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = compile_rules(["**/*.py", "!tests/**", "tests/conftest.py"])
        self.assertTrue(is_selected("src/a.py", rules))
        self.assertFalse(is_selected("tests/test_a.py", rules))
        self.assertTrue(is_selected("tests/conftest.py", rules))
        self.assertFalse(is_selected("README.md", rules))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertFalse(is_selected("a.py", ()))

    def test_only_negations_select_nothing(self) -> None:
        self.assertFalse(is_selected("a.py", compile_rules(["!*.py"])))

    def test_rejects_raw_string_rules(self) -> None:
        with self.assertRaises(GlobError):
            is_selected("a.py", ["*.py"])  # type: ignore[list-item]


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "src/pkg/a.py",
        "tests/test_a.py",
        "tests/conftest.py",
        "README.md",
        ".github/ci.py",
        "src/pkg/a.py",
    ]

    def test_happy_path_is_sorted_and_deduplicated(self) -> None:
        result = filter_paths(self.PATHS, ["**/*.py", "!tests/**", "tests/conftest.py"])
        self.assertEqual(result, ("src/pkg/a.py", "src/pkg/b.py", "tests/conftest.py"))

    def test_is_deterministic_across_input_order(self) -> None:
        rules = ["**", "!*.md"]
        self.assertEqual(filter_paths(self.PATHS, rules), filter_paths(reversed(self.PATHS), rules))
        self.assertEqual(
            filter_paths(self.PATHS, rules),
            ("src/pkg/a.py", "src/pkg/b.py", "tests/conftest.py", "tests/test_a.py"),
        )

    def test_rule_order_matters(self) -> None:
        self.assertEqual(filter_paths(["a.py"], ["!*.py", "*.py"]), ("a.py",))
        self.assertEqual(filter_paths(["a.py"], ["*.py", "!*.py"]), ())

    def test_dot_directories_need_explicit_rules(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, [".github/**"]), (".github/ci.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_rejects_traversal_and_malformed_records(self) -> None:
        cases = [
            (["../secret"], ["**"]),
            (["a/../../b"], ["**"]),
            (["/etc/passwd"], ["**"]),
            (["ok", None], ["**"]),
            (["ok"], ["!../**"]),
            (["ok"], ["**", 1]),
            ("ok", ["**"]),
            (["ok"], "**"),
        ]
        for paths, rules in cases:
            with self.subTest(paths=paths, rules=rules), self.assertRaises(GlobError):
                filter_paths(paths, rules)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
