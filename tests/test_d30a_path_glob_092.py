import dataclasses
import unittest

from repo_ready.d30a_path_glob_092 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestMatchPathBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))
        self.assertFalse(match_path("src/app.py", "src/app"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertFalse(match_path("src/*.py", "src/.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(match_path("a*b", "ab"))
        self.assertTrue(match_path("a*b", "aXYZb"))

    def test_question_matches_exactly_one_non_slash_char(self) -> None:
        self.assertTrue(match_path("file?.txt", "file1.txt"))
        self.assertFalse(match_path("file?.txt", "file.txt"))
        self.assertFalse(match_path("file?.txt", "file12.txt"))

    def test_bracket_set_and_negated_set(self) -> None:
        self.assertTrue(match_path("v[0-9].md", "v3.md"))
        self.assertFalse(match_path("v[0-9].md", "va.md"))
        self.assertTrue(match_path("v[!0-9].md", "va.md"))
        self.assertTrue(match_path("v[^0-9].md", "va.md"))
        self.assertFalse(match_path("v[!0-9].md", "v3.md"))

    def test_bracket_set_with_leading_close_bracket_and_dash(self) -> None:
        self.assertTrue(match_path("x[]]", "x]"))
        self.assertTrue(match_path("x[a-]", "x-"))
        self.assertTrue(match_path("x[a-]", "xa"))

    def test_backslash_escapes_special_characters(self) -> None:
        self.assertTrue(match_path(r"a\*b", "a*b"))
        self.assertFalse(match_path(r"a\*b", "aXb"))
        self.assertTrue(match_path(r"a\?", "a?"))
        self.assertTrue(match_path(r"\[x\]", "[x]"))
        self.assertTrue(match_path(r"\!x", "!x"))

    def test_star_does_not_cross_segments(self) -> None:
        self.assertFalse(match_path("*", "a/b"))
        self.assertTrue(match_path("*", "ab"))

    def test_question_does_not_cross_segments(self) -> None:
        self.assertFalse(match_path("a?b", "a/b"))

    def test_leading_dot_needs_explicit_pattern(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))
        self.assertTrue(match_path(r"\.env", ".env"))

    def test_leading_dot_in_later_segment_is_protected_too(self) -> None:
        self.assertFalse(match_path("src/*", "src/.hidden"))
        self.assertTrue(match_path("src/.*", "src/.hidden"))

    def test_middle_dot_is_ordinary(self) -> None:
        self.assertTrue(match_path("a*.py", "a.b.py"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/app.py", "src/app.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/app.py", "src/a/b/c/app.py"))
        self.assertFalse(match_path("src/**/app.py", "lib/a/app.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/conftest.py", "conftest.py"))
        self.assertTrue(match_path("**/conftest.py", "a/b/conftest.py"))
        self.assertFalse(match_path("**/conftest.py", "a/conftest.py.bak"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("docs/**", "docs/a.md"))
        self.assertTrue(match_path("docs/**", "docs/a/b/c.md"))
        self.assertTrue(match_path("docs/**", "docs"))
        self.assertFalse(match_path("docs/**", "other/a.md"))

    def test_lone_double_star_matches_any_visible_path(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_does_not_enter_hidden_directories(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))
        self.assertFalse(match_path("**/x.py", "a/.cache/x.py"))
        self.assertFalse(match_path("**", ".config"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))

    def test_double_star_with_star_segments(self) -> None:
        self.assertTrue(match_path("**/test_*.py", "tests/unit/test_x.py"))
        self.assertFalse(match_path("**/test_*.py", "tests/unit/x_test.py"))

    def test_consecutive_double_stars_behave_like_one(self) -> None:
        self.assertTrue(match_path("a/**/**/b", "a/x/y/b"))
        self.assertTrue(match_path("a/**/**/b", "a/b"))

    def test_matching_is_linear_on_pathological_patterns(self) -> None:
        pattern = "/".join(["**"] * 30) + "/z"
        path = "/".join(["a"] * 200)
        self.assertFalse(match_path(pattern, path))


class TestValidatePathAndPattern(unittest.TestCase):
    def test_valid_paths_are_returned_unchanged(self) -> None:
        for path in ("a", "a/b.txt", ".github/x", "a..b", "...", "a b/c"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_valid_patterns_are_returned_unchanged(self) -> None:
        for pattern in ("*", "**", "a/**/b", "[!a]*", r"\*", "x.py"):
            with self.subTest(pattern=pattern):
                self.assertEqual(validate_pattern(pattern), pattern)

    def test_empty_strings_are_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_absolute_paths_are_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")
        with self.assertRaises(PathGlobError):
            validate_pattern("/etc/*")

    def test_traversal_segments_are_rejected(self) -> None:
        for bad in ("..", "../x", "a/../b", "a/..", "./a", "a/./b", "."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)
        for bad in ("../*", "a/../b", "a/./*", "."):
            with self.subTest(pattern=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_empty_segments_are_rejected(self) -> None:
        for bad in ("a//b", "a/", "//a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)
            with self.subTest(pattern=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_nul_characters_are_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")
        with self.assertRaises(PathGlobError):
            validate_pattern("a\x00b")

    def test_backslash_is_rejected_in_paths_only(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\\b")
        self.assertEqual(validate_pattern(r"a\*"), r"a\*")

    def test_double_star_must_be_whole_segment(self) -> None:
        for bad in ("a**", "**b", "a/x**y/b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_malformed_brackets_are_rejected(self) -> None:
        for bad in ("[abc", "a[", "[]", "[!]", "[z-a]", "x[\\"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_dangling_escape_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("abc\\")

    def test_wrong_types_raise_type_error(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_path(bad)  # type: ignore[arg-type]
            with self.subTest(pattern=bad), self.assertRaises(TypeError):
                validate_pattern(bad)  # type: ignore[arg-type]


class TestRules(unittest.TestCase):
    def test_parse_rule_plain(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule(pattern="src/**", negated=False))

    def test_parse_rule_negated(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule(pattern="src/gen/**", negated=True))

    def test_escaped_bang_is_literal_not_negation(self) -> None:
        rule = parse_rule(r"\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(match_path(rule.pattern, "!important"))

    def test_double_bang_negates_a_literal_bang_pattern(self) -> None:
        rule = parse_rule("!!x")
        self.assertTrue(rule.negated)
        self.assertEqual(rule.pattern, "!x")

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_parse_rule_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_glob_rule_is_frozen_and_validated(self) -> None:
        rule = GlobRule("a/*")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]
        with self.assertRaises(PathGlobError):
            GlobRule("../escape")

    def test_glob_rule_rejects_non_bool_negated(self) -> None:
        for bad in (1, 0, "yes", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                GlobRule("a", negated=bad)  # type: ignore[arg-type]

    def test_parse_rules_keeps_order(self) -> None:
        rules = parse_rules(["a/**", "!a/b", "c"])
        self.assertEqual([r.pattern for r in rules], ["a/**", "a/b", "c"])
        self.assertEqual([r.negated for r in rules], [False, True, False])

    def test_parse_rules_empty_sequence(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_parse_rules_rejects_string_and_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules("a/**")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rules([None])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            parse_rules(["ok", "!"])


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/app.py", "src/gen/x.py", "docs/a.md", "README.md", ".env"]

    def test_plain_rules_select_union(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "*.md"], self.PATHS),
            ("README.md", "src/app.py", "src/gen/x.py"),
        )

    def test_negation_removes_earlier_matches(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "!src/gen/**"], self.PATHS),
            ("src/app.py",),
        )

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(select_paths(["src/**", "!src/gen/**", "src/gen/x.py"], self.PATHS),
                         ("src/app.py", "src/gen/x.py"))

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(select_paths(["!src/**", "src/app.py"], ["src/app.py"]), ("src/app.py",))
        self.assertEqual(select_paths(["!src/**", "src/**"], ["src/app.py"]), ("src/app.py",))

    def test_only_negated_rules_select_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_empty_rules_or_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths((), ()), ())

    def test_result_is_sorted_and_unique(self) -> None:
        result = select_paths(["**"], ["b", "a", "b", "A", "a/z"])
        self.assertEqual(result, ("A", "a", "a/z", "b"))

    def test_result_is_independent_of_input_order(self) -> None:
        forward = select_paths(["**"], ["z/1", "a/2", "m"])
        reverse = select_paths(["**"], ["m", "a/2", "z/1"])
        self.assertEqual(forward, reverse)
        self.assertEqual(forward, ("a/2", "m", "z/1"))

    def test_accepts_glob_rule_objects_and_strings_mixed(self) -> None:
        rules = [GlobRule("src/**"), "!src/gen/**"]
        self.assertEqual(select_paths(rules, self.PATHS), ("src/app.py",))

    def test_accepts_generators_for_paths_and_rules(self) -> None:
        rules = (r for r in ["src/**"])
        paths = (p for p in self.PATHS)
        self.assertEqual(select_paths(rules, paths), ("src/app.py", "src/gen/x.py"))

    def test_hidden_files_are_not_selected_by_star(self) -> None:
        self.assertEqual(select_paths(["*"], self.PATHS), ("README.md",))

    def test_invalid_path_raises_even_without_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([], ["ok", "../escape"])

    def test_invalid_path_in_list_raises(self) -> None:
        for bad in ("", "/abs", "a//b", "a/../b", "a\\b", "x\x00"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(["**"], ["ok", bad])

    def test_wrong_path_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], "a.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], ["a.py", 3])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            select_paths(["**"], [["a.py"]])  # type: ignore[list-item]

    def test_wrong_rule_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("**", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths([None], ["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            select_paths([("a",)], ["a"])  # type: ignore[list-item]

    def test_invalid_rule_string_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["a/**b"], ["a/x"])
        with self.assertRaises(PathGlobError):
            select_paths([""], ["a"])

    def test_none_rules_is_type_error_not_empty(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
