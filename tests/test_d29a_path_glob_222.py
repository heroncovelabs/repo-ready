import dataclasses
import unittest

from repo_ready.d29a_path_glob_222 import (
    GlobRule,
    PathGlobError,
    compile_rules,
    filter_paths,
    match_path,
    parse_rule,
)


class TestMatchPathBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*.py", "src/x.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_one_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_path("file[12].txt", "file2.txt"))
        self.assertFalse(match_path("file[12].txt", "file3.txt"))

    def test_bracket_class_with_slash_not_crossed_by_star(self) -> None:
        self.assertFalse(match_path("a[*]b", "a/b"))

    def test_negated_bracket_class(self) -> None:
        self.assertTrue(match_path("file[!12].txt", "file3.txt"))
        self.assertFalse(match_path("file[!12].txt", "file1.txt"))

    def test_caret_negated_bracket_class(self) -> None:
        self.assertTrue(match_path("file[^12].txt", "file3.txt"))
        self.assertFalse(match_path("file[^12].txt", "file2.txt"))

    def test_bracket_class_cannot_contain_slash(self) -> None:
        # The '/' splits the pattern into segments, leaving '[' unbalanced.
        with self.assertRaises(PathGlobError):
            match_path("a[/]b", "a/b")

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_leading_dot_needs_explicit_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))

    def test_dot_inside_name_is_ordinary(self) -> None:
        self.assertTrue(match_path("*.py", "a.b.py"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_one_segment(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/pkg/a.py"))

    def test_double_star_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_double_star_requires_suffix(self) -> None:
        self.assertFalse(match_path("src/**/a.py", "src/x/b.py"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertTrue(match_path("src/**", "src/x/y/z"))

    def test_trailing_double_star_matches_directory_itself(self) -> None:
        self.assertTrue(match_path("src/**", "src"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/conftest.py", "conftest.py"))
        self.assertTrue(match_path("**/conftest.py", "a/b/conftest.py"))
        self.assertFalse(match_path("**/conftest.py", "a/b/conftest.txt"))

    def test_lone_double_star_matches_any_visible_path(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_does_not_descend_into_hidden_directory(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))
        self.assertFalse(match_path("**", ".hidden/a"))

    def test_double_star_can_match_explicit_hidden_segment(self) -> None:
        self.assertTrue(match_path(".github/**/*.yml", ".github/workflows/ci.yml"))

    def test_double_star_with_star_segment(self) -> None:
        self.assertTrue(match_path("**/*.md", "docs/guide/intro.md"))
        self.assertFalse(match_path("**/*.md", "docs/guide/intro.rst"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(match_path("**/**/a", "a"))
        self.assertTrue(match_path("**/**/a", "x/y/a"))

    def test_deep_path_does_not_recurse_out(self) -> None:
        depth = 5000
        path = "/".join(["d"] * depth) + "/f.txt"
        self.assertTrue(match_path("**/f.txt", path))
        self.assertFalse(match_path("**/g.txt", path))


class TestMatchPathValidation(unittest.TestCase):
    def assertRejects(self, pattern: object, path: object) -> None:
        with self.assertRaises(PathGlobError):
            match_path(pattern, path)

    def test_pattern_must_be_str(self) -> None:
        self.assertRejects(["a"], "a")
        self.assertRejects(None, "a")
        self.assertRejects(b"a", "a")

    def test_path_must_be_str(self) -> None:
        self.assertRejects("a", ["a"])
        self.assertRejects("a", None)
        self.assertRejects("a", 1)

    def test_empty_pattern_rejected(self) -> None:
        self.assertRejects("", "a")

    def test_empty_path_rejected(self) -> None:
        self.assertRejects("a", "")

    def test_negated_pattern_rejected_by_match_path(self) -> None:
        self.assertRejects("!a", "a")

    def test_bare_negation_rejected(self) -> None:
        self.assertRejects("!", "a")

    def test_absolute_pattern_rejected(self) -> None:
        self.assertRejects("/etc/*", "etc/x")

    def test_absolute_path_rejected(self) -> None:
        self.assertRejects("*", "/etc/passwd")

    def test_trailing_slash_rejected(self) -> None:
        self.assertRejects("src/", "src/a")
        self.assertRejects("src/*", "src/a/")

    def test_empty_segments_rejected(self) -> None:
        self.assertRejects("src//a", "src/a")
        self.assertRejects("src/a", "src//a")

    def test_dot_segments_rejected(self) -> None:
        self.assertRejects("./src", "src/a")
        self.assertRejects("src/./a", "src/a")
        self.assertRejects("src/a", "./src/a")

    def test_traversal_rejected_in_pattern(self) -> None:
        self.assertRejects("../secret", "secret")
        self.assertRejects("src/../*", "src/a")

    def test_traversal_rejected_in_path(self) -> None:
        self.assertRejects("src/**", "src/../etc/passwd")
        self.assertRejects("**", "..")

    def test_backslash_rejected(self) -> None:
        self.assertRejects("src\\*", "src/a")
        self.assertRejects("src/*", "src\\a")

    def test_nul_and_control_characters_rejected(self) -> None:
        self.assertRejects("a\x00b", "ab")
        self.assertRejects("a\nb", "a\nb")
        self.assertRejects("a", "a\x7f")

    def test_lone_surrogate_rejected(self) -> None:
        self.assertRejects("a\udc80", "a")

    def test_double_star_inside_segment_rejected(self) -> None:
        self.assertRejects("src/a**", "src/a")
        self.assertRejects("**a/b", "a/b")

    def test_unbalanced_bracket_rejected(self) -> None:
        self.assertRejects("file[12.txt", "file1.txt")
        self.assertRejects("a[]", "a]")

    def test_bracket_with_leading_close_bracket_accepted(self) -> None:
        self.assertTrue(match_path("a[]]", "a]"))


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_rule_matches_method(self) -> None:
        self.assertTrue(GlobRule("a/*").matches("a/b"))
        self.assertFalse(GlobRule("a/*").matches("a/b/c"))

    def test_rule_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", 1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", "yes")  # type: ignore[arg-type]

    def test_negation_only_special_as_first_character(self) -> None:
        self.assertEqual(parse_rule("a!b"), GlobRule("a!b", False))

    def test_rule_dataclass_validates_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")
        with self.assertRaises(PathGlobError):
            GlobRule(None)  # type: ignore[arg-type]

    def test_parse_rule_rejects_non_str(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    parse_rule(bad)

    def test_parse_rule_rejects_bare_negation(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_parse_rule_strips_only_one_negation(self) -> None:
        # "!!x" is a negated rule whose body "!x" is an ordinary name.
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", True))


class TestCompileRules(unittest.TestCase):
    def test_order_is_preserved(self) -> None:
        rules = compile_rules(["a/**", "!a/b", "a/b/c"])
        self.assertEqual([r.negated for r in rules], [False, True, False])
        self.assertEqual(rules[0].pattern, "a/**")

    def test_accepts_glob_rule_instances(self) -> None:
        rules = compile_rules([GlobRule("a/*"), "!a/b"])
        self.assertEqual(rules, (GlobRule("a/*"), GlobRule("a/b", True)))

    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(compile_rules([]), ())

    def test_generator_input(self) -> None:
        self.assertEqual(compile_rules(p for p in ["a"]), (GlobRule("a"),))

    def test_rejects_str_as_collection(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules("a/**")

    def test_rejects_none_collection(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules(None)

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules(42)

    def test_rejects_bad_item_anywhere(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules(["a", 3])
        with self.assertRaises(PathGlobError):
            compile_rules(["a", ["b"]])


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/a.py", "src/pkg/b.py", "src/gen/c.py", "docs/d.md", ".env", "src/.hid.py"]

    def test_positive_rule(self) -> None:
        self.assertEqual(
            filter_paths(["src/**/*.py"], self.PATHS),
            ("src/a.py", "src/gen/c.py", "src/pkg/b.py"),
        )

    def test_negation_excludes_after_positive(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/gen/**"], self.PATHS),
            ("src/a.py", "src/pkg/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/gen/**", "src/gen/c.py"], self.PATHS),
            ("src/a.py", "src/gen/c.py", "src/pkg/b.py"),
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(
            filter_paths(["!src/a.py", "src/*.py"], self.PATHS),
            ("src/a.py",),
        )

    def test_only_negation_keeps_nothing(self) -> None:
        self.assertEqual(filter_paths(["!src/**"], self.PATHS), ())

    def test_no_rules_keeps_nothing(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())

    def test_no_paths_gives_empty(self) -> None:
        self.assertEqual(filter_paths(["**"], []), ())

    def test_output_is_sorted_and_unique(self) -> None:
        result = filter_paths(["**", "**"], ["b", "a", "b", "c", "a"])
        self.assertEqual(result, ("a", "b", "c"))

    def test_output_independent_of_input_order(self) -> None:
        forward = filter_paths(["src/**"], self.PATHS)
        backward = filter_paths(["src/**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)

    def test_sort_is_codepoint_order(self) -> None:
        self.assertEqual(filter_paths(["*"], ["b", "B", "a"]), ("B", "a", "b"))

    def test_hidden_files_need_explicit_pattern(self) -> None:
        self.assertEqual(filter_paths(["*"], [".env"]), ())
        self.assertEqual(filter_paths([".*"], [".env"]), (".env",))

    def test_accepts_glob_rule_instances(self) -> None:
        self.assertEqual(
            filter_paths([GlobRule("src/**"), GlobRule("src/gen/**", True)], self.PATHS),
            ("src/a.py", "src/pkg/b.py"),
        )

    def test_paths_are_validated_even_without_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths([], ["ok", "../bad"])

    def test_paths_are_validated_when_patterns_match_nothing(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["nomatch"], ["a", None])

    def test_invalid_path_record_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"], "/abs", "a/", "a//b", "a/./b", "a/../b", "a\\b", "", "a\x00"):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    filter_paths(["**"], [bad])

    def test_paths_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], "a/b")

    def test_paths_must_be_iterable(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], None)
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], 5)

    def test_patterns_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths("**", ["a"])

    def test_invalid_pattern_record_rejected(self) -> None:
        for bad in (None, 1, "", "!", "/abs", "a/", "a//b", "../x", "a**", "a\\b"):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    filter_paths([bad], ["a"])

    def test_generator_paths(self) -> None:
        self.assertEqual(filter_paths(["*"], (p for p in ["x", "y"])), ("x", "y"))


class TestErrorType(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))

    def test_wrong_type_raises_path_glob_error_not_type_error(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], [[ "a" ]])


if __name__ == "__main__":
    unittest.main()
