import dataclasses
import unittest

from repo_ready.d29a_path_glob_062 import (
    GlobRule,
    PathGlobError,
    filter_paths,
    match_path,
    normalize_path,
    parse_rule,
    validate_pattern,
)


class TestMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*.py", "src/.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_one_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileA.txt"))

    def test_negated_character_class(self) -> None:
        self.assertTrue(match_path("file[!0-9].txt", "fileA.txt"))
        self.assertFalse(match_path("file[!0-9].txt", "file1.txt"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_dotfiles_not_special(self) -> None:
        self.assertTrue(match_path("*", ".hidden"))

    def test_pattern_must_match_whole_path(self) -> None:
        self.assertFalse(match_path("src", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "x/src/a.py"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_one_segment(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/pkg/a.py"))

    def test_double_star_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_double_star_leading(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "deep/er/a.py"))

    def test_double_star_trailing_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b/c"))
        self.assertFalse(match_path("src/**", "other/a"))

    def test_double_star_alone_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_inside_segment_acts_like_star(self) -> None:
        self.assertTrue(match_path("src/a**.py", "src/abc.py"))
        self.assertFalse(match_path("src/a**.py", "src/x/abc.py"))

    def test_double_star_does_not_match_wrong_suffix(self) -> None:
        self.assertFalse(match_path("src/**/a.py", "src/a.txt"))


class TestNormalizeAndValidate(unittest.TestCase):
    def test_normalize_returns_input(self) -> None:
        self.assertEqual(normalize_path("a/b.txt"), "a/b.txt")

    def test_validate_pattern_returns_input(self) -> None:
        self.assertEqual(validate_pattern("a/**/*.py"), "a/**/*.py")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("")

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("/etc/passwd")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("/etc/*", "etc/x")

    def test_parent_traversal_rejected_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a/../b")

    def test_parent_traversal_rejected_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../*", "x")

    def test_parent_traversal_leading_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("../secret")

    def test_current_dir_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a/./b")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a/b/")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a\x00b")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a\\b")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("file[abc.txt")

    def test_bracket_with_leading_close_bracket_accepted(self) -> None:
        self.assertTrue(match_path("x[]]", "x]"))

    def test_non_string_path_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    normalize_path(bad)

    def test_non_string_pattern_rejected(self) -> None:
        for bad in (None, 1.5, b"*", ["*"]):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    validate_pattern(bad)

    def test_match_path_rejects_bad_arguments(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            match_path("a", ["a"])  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_defaults_to_positive(self) -> None:
        self.assertFalse(GlobRule("*.py").negated)

    def test_frozen(self) -> None:
        rule = GlobRule("*.py")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]

    def test_invalid_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("")

    def test_non_bool_negated_rejected(self) -> None:
        for bad in (1, "yes", None):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    GlobRule("*.py", negated=bad)  # type: ignore[arg-type]

    def test_parse_rule_string_positive(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))

    def test_parse_rule_string_negated(self) -> None:
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_parse_rule_bare_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_parse_rule_passthrough(self) -> None:
        rule = GlobRule("a", negated=True)
        self.assertIs(parse_rule(rule), rule)

    def test_parse_rule_bad_type_rejected(self) -> None:
        for bad in (None, 3, ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    parse_rule(bad)


class TestFilterPaths(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(["a", "b"], []), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(filter_paths([], ["*"]), ())

    def test_single_positive_rule(self) -> None:
        self.assertEqual(filter_paths(["a.py", "b.txt"], ["*.py"]), ("a.py",))

    def test_negation_removes_matches(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "src/c.txt"]
        self.assertEqual(
            filter_paths(paths, ["src/**/*.py", "!src/gen/**"]),
            ("src/a.py",),
        )

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(filter_paths(["a.py"], ["!*.py", "*.py"]), ("a.py",))
        self.assertEqual(filter_paths(["a.py"], ["*.py", "!*.py"]), ())

    def test_negation_before_positive_does_not_remove(self) -> None:
        self.assertEqual(filter_paths(["a.py"], ["!a.py", "*.py"]), ("a.py",))

    def test_glob_rule_objects_accepted(self) -> None:
        rules = [GlobRule("**/*.py"), GlobRule("x/**", negated=True)]
        self.assertEqual(filter_paths(["a.py", "x/b.py"], rules), ("a.py",))

    def test_mixed_rule_types(self) -> None:
        rules = ["**", GlobRule("*.md", negated=True)]
        self.assertEqual(filter_paths(["a.md", "b.py"], rules), ("b.py",))

    def test_output_sorted_and_deduplicated(self) -> None:
        paths = ["b.py", "a.py", "b.py", "C.py"]
        self.assertEqual(filter_paths(paths, ["*.py"]), ("C.py", "a.py", "b.py"))

    def test_output_is_tuple(self) -> None:
        self.assertIsInstance(filter_paths(["a"], ["a"]), tuple)

    def test_generator_input_accepted(self) -> None:
        self.assertEqual(filter_paths((p for p in ["a", "b"]), ["a"]), ("a",))

    def test_deterministic_across_input_orders(self) -> None:
        rules = ["**/*.py", "!tests/**"]
        first = filter_paths(["src/b.py", "tests/t.py", "src/a.py"], rules)
        second = filter_paths(["src/a.py", "src/b.py", "tests/t.py"], rules)
        self.assertEqual(first, second)
        self.assertEqual(first, ("src/a.py", "src/b.py"))

    def test_bad_path_rejected_even_if_unmatched(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a", "../b"], ["a"])

    def test_bad_rule_rejected_even_without_matching_path(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], ["a", "/abs"])

    def test_bad_rule_rejected_with_no_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths([], ["a//b"])

    def test_string_paths_argument_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths("abc", ["*"])  # type: ignore[arg-type]

    def test_bytes_paths_argument_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(b"abc", ["*"])  # type: ignore[arg-type]

    def test_non_iterable_paths_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(None, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            filter_paths(42, ["*"])  # type: ignore[arg-type]

    def test_non_string_path_item_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a", None], ["*"])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            filter_paths([["a"]], ["*"])  # type: ignore[list-item]

    def test_string_rules_argument_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], "*")  # type: ignore[arg-type]

    def test_non_sequence_rules_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], None)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], {"*"})  # type: ignore[arg-type]

    def test_single_glob_rule_not_a_sequence_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], GlobRule("a"))  # type: ignore[arg-type]

    def test_non_rule_item_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], [None])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            filter_paths(["a"], [1])  # type: ignore[list-item]

    def test_all_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
