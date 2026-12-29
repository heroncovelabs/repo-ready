import dataclasses
import unittest

from repo_ready.d29a_path_glob_142 import (
    GlobRule,
    PathGlobError,
    match_pattern,
    parse_rule,
    path_glob,
    validate_path,
    validate_pattern,
)


class TestMatchPattern(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src/b.py"))

    def test_star_stays_inside_one_segment(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_star_may_match_empty(self) -> None:
        self.assertTrue(match_pattern("src/*", "src/x"))
        self.assertTrue(match_pattern("a*b", "ab"))

    def test_question_mark_matches_exactly_one_character(self) -> None:
        self.assertTrue(match_pattern("a?c", "abc"))
        self.assertFalse(match_pattern("a?c", "ac"))
        self.assertFalse(match_pattern("a?c", "a/c"))

    def test_character_class(self) -> None:
        self.assertTrue(match_pattern("[ab].txt", "a.txt"))
        self.assertFalse(match_pattern("[ab].txt", "c.txt"))
        self.assertTrue(match_pattern("[a-c]x", "bx"))
        self.assertFalse(match_pattern("[a-c]x", "dx"))

    def test_negated_character_class(self) -> None:
        self.assertTrue(match_pattern("[!a]x", "bx"))
        self.assertFalse(match_pattern("[!a]x", "ax"))
        self.assertTrue(match_pattern("[^a]x", "bx"))
        self.assertFalse(match_pattern("[^a]x", "ax"))

    def test_dash_literal_at_edges_of_class(self) -> None:
        self.assertTrue(match_pattern("[-a]x", "-x"))
        self.assertTrue(match_pattern("[a-]x", "-x"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_pattern("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(match_pattern("a+b(c).txt", "aab(c).txt"))
        self.assertTrue(match_pattern("a$^|{}", "a$^|{}"))

    def test_dotfiles_are_matched_like_other_names(self) -> None:
        self.assertTrue(match_pattern("*", ".hidden"))
        self.assertTrue(match_pattern("*/x", ".d/x"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_pattern("src/**/a.py", "lib/x/a.py"))

    def test_leading_and_trailing_recursive(self) -> None:
        self.assertTrue(match_pattern("**/a.py", "a.py"))
        self.assertTrue(match_pattern("**/a.py", "x/y/a.py"))
        self.assertTrue(match_pattern("src/**", "src/x/y"))
        self.assertTrue(match_pattern("src/**", "src/x"))
        self.assertTrue(match_pattern("src/**", "src"))  # zero segments allowed

    def test_only_recursive(self) -> None:
        self.assertTrue(match_pattern("**", "a"))
        self.assertTrue(match_pattern("**", "a/b/c"))

    def test_multiple_recursive_segments(self) -> None:
        self.assertTrue(match_pattern("**/a/**/b", "a/b"))
        self.assertTrue(match_pattern("**/a/**/b", "x/a/y/z/b"))
        self.assertFalse(match_pattern("**/a/**/b", "x/b/a"))

    def test_pattern_must_match_whole_path(self) -> None:
        self.assertFalse(match_pattern("src", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src"))


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/**/x.py"), GlobRule("src/**/x.py", True))

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_rule_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", 1)  # type: ignore[arg-type]

    def test_rule_rejects_bang_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("!a")

    def test_rule_validates_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../a")

    def test_rejects_bare_bang(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_rejects_empty_text(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                parse_rule(bad)


class TestPatternValidation(unittest.TestCase):
    def test_accepts_valid_patterns(self) -> None:
        for pattern in ("a", "src/**/*.py", "[!a-z]?", "**", "a/**"):
            with self.subTest(pattern=pattern):
                self.assertEqual(validate_pattern(pattern), pattern)

    def test_rejects_empty_and_non_str(self) -> None:
        for bad in ("", None, 0, False, b"a", ["a"], ()):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_absolute_and_trailing_slash(self) -> None:
        for bad in ("/a", "a/", "a//b", "./a", "a/./b", "a/../b", "../a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_mixed_recursive(self) -> None:
        for bad in ("a**", "**b", "a**b/c", "x/a**/y"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_unclosed_or_empty_class(self) -> None:
        for bad in ("a[", "a[bc", "a[]", "a[!]", "[z-a]"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_backslash_and_control_characters(self) -> None:
        for bad in ("a\\b", "a\x00b", "a\nb", "a\x7fb"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_too_long(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a" * 4097)
        self.assertEqual(validate_pattern("a" * 4096), "a" * 4096)


class TestPathValidation(unittest.TestCase):
    def test_accepts_relative_paths(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")
        self.assertEqual(validate_path(".github/x"), ".github/x")

    def test_rejects_traversal(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/..", "./a", "a/."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_absolute(self) -> None:
        for bad in ("/etc/passwd", "/"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_empty_segments_and_trailing_slash(self) -> None:
        for bad in ("a//b", "a/", "//"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_glob_chars_allowed_backslash_rejected(self) -> None:
        self.assertEqual(validate_path("a*b"), "a*b")
        with self.assertRaises(PathGlobError):
            validate_path("a\\..\\b")

    def test_rejects_non_str_and_empty(self) -> None:
        for bad in ("", None, 3, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_nul(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00")

    def test_match_pattern_validates_path_too(self) -> None:
        with self.assertRaises(PathGlobError):
            match_pattern("**", "../etc")
        with self.assertRaises(PathGlobError):
            match_pattern("a/**", "/a/b")


class TestPathGlob(unittest.TestCase):
    PATHS = ("src/b.py", "src/a.py", "docs/index.md", "src/pkg/c.py", "README.md")

    def test_selects_and_sorts(self) -> None:
        self.assertEqual(
            path_glob(["src/**/*.py"], self.PATHS),
            ("src/a.py", "src/b.py", "src/pkg/c.py"),
        )

    def test_output_is_sorted_by_code_point(self) -> None:
        self.assertEqual(path_glob(["**"], ["b", "B", "a", "_"]), ("B", "_", "a", "b"))

    def test_deduplicates(self) -> None:
        self.assertEqual(path_glob(["**"], ["a", "a", "b"]), ("a", "b"))

    def test_unmatched_paths_dropped(self) -> None:
        self.assertEqual(path_glob(["*.md"], self.PATHS), ("README.md",))

    def test_negation_last_match_wins(self) -> None:
        self.assertEqual(
            path_glob(["src/**", "!src/pkg/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_reinclusion_after_negation(self) -> None:
        self.assertEqual(
            path_glob(["**/*.py", "!src/**", "src/pkg/c.py"], self.PATHS),
            ("src/pkg/c.py",),
        )

    def test_negation_before_include_has_no_effect(self) -> None:
        self.assertEqual(
            path_glob(["!src/a.py", "src/*.py"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(path_glob(["!**"], self.PATHS), ())

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("src/pkg/**", negated=True)]
        self.assertEqual(path_glob(rules, self.PATHS), ("src/a.py", "src/b.py"))

    def test_mixes_strings_and_rule_objects(self) -> None:
        rules = ["docs/**", GlobRule("*.md", negated=True)]
        self.assertEqual(path_glob(rules, self.PATHS), ("docs/index.md",))

    def test_empty_rules_and_paths(self) -> None:
        self.assertEqual(path_glob([], self.PATHS), ())
        self.assertEqual(path_glob(["**"], []), ())
        self.assertEqual(path_glob((), ()), ())

    def test_accepts_tuples(self) -> None:
        self.assertEqual(path_glob(("a",), ("a", "b")), ("a",))

    def test_rejects_str_as_rules_or_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob("**", ["a"])
        with self.assertRaises(PathGlobError):
            path_glob(["**"], "a")

    def test_rejects_non_sequence_inputs(self) -> None:
        for bad in (None, 1, {"a": 1}, {"a"}, b"a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(bad, ["a"])
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(["**"], bad)

    def test_rejects_malformed_rule_records(self) -> None:
        for bad in (None, 1, ["a"], "", "!", "a/", "../a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob([bad], ["a"])

    def test_rejects_bad_path_even_if_no_rule_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["nomatch"], ["a", "../escape"])

    def test_rejects_bad_path_record_types(self) -> None:
        for bad in (None, 1, ["a"], b"a", ""):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(["**"], ["a", bad])

    def test_rejects_bad_rule_even_with_no_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a["], [])

    def test_rejects_non_bool_negation_in_rule_object(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([GlobRule("a", negated=0)], ["a"])  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            path_glob(["**"], ["/abs"])

    def test_deterministic_across_calls(self) -> None:
        first = path_glob(["**/*.py"], self.PATHS)
        second = path_glob(["**/*.py"], list(reversed(self.PATHS)))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
