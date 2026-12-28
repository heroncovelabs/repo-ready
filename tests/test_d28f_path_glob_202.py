import dataclasses
import itertools
import unittest

from repo_ready.d28f_path_glob_202 import (
    GlobError,
    GlobRule,
    match_path,
    match_paths,
    normalize_path,
)


class TestNormalizePath(unittest.TestCase):
    def test_canonicalizes_dots_and_slashes(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("a/./b"), "a/b")
        self.assertEqual(normalize_path("file.txt"), "file.txt")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", ".", "./", "/etc", "../x", "a/../b", "a/..", "a\\b", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../secret")


class TestSegmentWildcards(unittest.TestCase):
    def test_star_question_and_literal(self) -> None:
        self.assertTrue(match_path("*.py", "main.py"))
        self.assertTrue(match_path("*", "x"))
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertTrue(match_path("src/main.py", "src/main.py"))
        self.assertFalse(match_path("src/main.py", "src/main.pyc"))

    def test_wildcards_do_not_cross_slash(self) -> None:
        self.assertFalse(match_path("*.py", "src/main.py"))
        self.assertFalse(match_path("src?main.py", "src/main.py"))
        self.assertTrue(match_path("*/*.py", "src/main.py"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(1).txt", "a+b(1).txt"))
        self.assertFalse(match_path("a.b", "axb"))
        self.assertTrue(match_path("$x^", "$x^"))

    def test_bracket_sets_and_ranges(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "filex.txt"))
        self.assertTrue(match_path("[abc]", "b"))
        self.assertFalse(match_path("[abc]", "d"))
        self.assertTrue(match_path("[a-cx-z]", "y"))

    def test_negated_bracket_sets(self) -> None:
        self.assertTrue(match_path("[!a]", "b"))
        self.assertFalse(match_path("[!a]", "a"))
        self.assertTrue(match_path("[^0-9]x", "ax"))
        self.assertFalse(match_path("[^0-9]x", "5x"))

    def test_bracket_literal_members(self) -> None:
        self.assertTrue(match_path("[]]", "]"))
        self.assertTrue(match_path("[!]]", "a"))
        self.assertFalse(match_path("[!]]", "]"))
        self.assertTrue(match_path("[a-]", "-"))

    def test_leading_dot_requires_explicit_match(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path("*.env", "prod.env"))
        self.assertTrue(match_path("a/.*/b", "a/.git/b"))


class TestRecursive(unittest.TestCase):
    def test_double_star_matches_zero_or_more_segments(self) -> None:
        for path in ("a.py", "src/a.py", "src/pkg/deep/a.py"):
            with self.subTest(path=path):
                self.assertTrue(match_path("**/*.py", path))
        self.assertFalse(match_path("**/*.py", "src/a.txt"))

    def test_double_star_in_middle_and_end(self) -> None:
        self.assertTrue(match_path("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertFalse(match_path("src/**/test_*.py", "lib/test_a.py"))
        self.assertTrue(match_path("docs/**", "docs/a/b.md"))
        self.assertFalse(match_path("docs/**", "docsx/a.md"))
        self.assertTrue(match_path("**", "any/depth/file"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(match_path("a/**/**/b", "a/b"))
        self.assertTrue(match_path("a/**/**/b", "a/x/y/z/b"))

    def test_double_star_skips_hidden_segments(self) -> None:
        self.assertFalse(match_path("**/*.py", ".venv/lib/a.py"))
        self.assertFalse(match_path("**", ".git/config"))
        self.assertTrue(match_path(".venv/**/*.py", ".venv/lib/a.py"))

    def test_many_segments_do_not_blow_up(self) -> None:
        path = "/".join(["d"] * 200) + "/x.py"
        self.assertTrue(match_path("**/**/**/**/*.py", path))
        self.assertFalse(match_path("**/**/**/**/*.rs", path))


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("!*.log"), GlobRule("*.log", negated=True))
        self.assertEqual(GlobRule.parse("*.log"), GlobRule("*.log"))

    def test_pattern_is_normalized(self) -> None:
        self.assertEqual(GlobRule("./src//**/").pattern, "src/**")

    def test_matches_ignores_negation(self) -> None:
        rule = GlobRule.parse("!build/**")
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("src/out.o"))

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_rejects_invalid_patterns(self) -> None:
        bad_patterns = (
            "",
            "!",
            "/abs/*",
            "../*",
            "src/**/../x",
            "a\\b",
            "a**",
            "x/**b/y",
            "[abc",
            "[!]",
            "file[z-a]",
            "a\x00",
        )
        for bad in bad_patterns:
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                GlobRule.parse(bad)

    def test_rejects_non_string_pattern_and_bad_flag(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule.parse(3)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule(None)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_matches_rejects_traversal_path(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("**").matches("../etc/passwd")


class TestMatchPaths(unittest.TestCase):
    PATHS = (
        "src/app.py",
        "src/app_test.py",
        "src/pkg/util.py",
        "README.md",
        "build/out.log",
        "logs/keep.log",
        "logs/drop.log",
    )

    def test_selects_sorted_matches(self) -> None:
        self.assertEqual(
            match_paths(self.PATHS, ["**/*.py"]),
            ("src/app.py", "src/app_test.py", "src/pkg/util.py"),
        )

    def test_negation_excludes_and_last_rule_wins(self) -> None:
        rules = ["**/*.log", "!logs/*.log", "logs/keep.log"]
        self.assertEqual(match_paths(self.PATHS, rules), ("build/out.log", "logs/keep.log"))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(match_paths(self.PATHS, ["!**/*.py"]), ())

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(
            match_paths(self.PATHS, ["!src/app.py", "src/*.py"]),
            ("src/app.py", "src/app_test.py"),
        )

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("**/*_test.py", negated=True)]
        self.assertEqual(match_paths(self.PATHS, rules), ("src/app.py", "src/pkg/util.py"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(match_paths([], ["**"]), ())
        self.assertEqual(match_paths(self.PATHS, []), ())
        self.assertEqual(match_paths(iter(()), iter(())), ())

    def test_deduplicates_after_normalization(self) -> None:
        self.assertEqual(match_paths(["a/b", "./a//b", "a/b/"], ["a/*"]), ("a/b",))

    def test_order_is_segment_wise_and_input_independent(self) -> None:
        paths = ["a-b/x", "a/b", "a/a/z", "B", "a.txt"]
        expected = ("B", "a/a/z", "a/b", "a-b/x", "a.txt")
        for permutation in itertools.permutations(paths):
            with self.subTest(permutation=permutation):
                self.assertEqual(match_paths(permutation, ["**"]), expected)

    def test_match_path_honours_negation(self) -> None:
        self.assertFalse(match_path("!*.py", "a.py"))
        self.assertTrue(match_path("*.py", "a.py"))

    def test_rejects_traversal_and_absolute_paths(self) -> None:
        for bad in ("../outside", "src/../../x", "/etc/passwd"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                match_paths(["ok", bad], ["**"])

    def test_rejects_malformed_entries(self) -> None:
        with self.assertRaises(GlobError):
            match_paths(["ok", 5], ["**"])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            match_paths(["ok"], ["**", None])  # type: ignore[list-item]

    def test_rejects_bare_strings_and_non_iterables(self) -> None:
        with self.assertRaises(GlobError):
            match_paths("src/app.py", ["**"])
        with self.assertRaises(GlobError):
            match_paths(["a"], "**")
        with self.assertRaises(GlobError):
            match_paths(None, ["**"])  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            match_paths(["a"], 7)  # type: ignore[arg-type]

    def test_invalid_rule_rejected_even_without_paths(self) -> None:
        with self.assertRaises(GlobError):
            match_paths([], ["[unterminated"])


if __name__ == "__main__":
    unittest.main()
