import dataclasses
import unittest

from repo_ready.d28f_path_glob_172 import (
    GlobRule,
    PathGlobError,
    compile_rule,
    match_glob,
    path_glob,
    validate_path,
    validate_pattern,
)


class TestMatchGlob(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_glob("src/a.py", "src/a.py"))
        self.assertFalse(match_glob("src/a.py", "src/b.py"))

    def test_star_within_one_segment(self) -> None:
        self.assertTrue(match_glob("src/*.py", "src/a.py"))
        self.assertFalse(match_glob("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_glob("a?c", "abc"))
        self.assertFalse(match_glob("a?c", "ac"))
        self.assertFalse(match_glob("a?c", "a/c"))

    def test_character_class(self) -> None:
        self.assertTrue(match_glob("file[12].txt", "file2.txt"))
        self.assertFalse(match_glob("file[12].txt", "file3.txt"))
        self.assertTrue(match_glob("file[!12].txt", "file3.txt"))

    def test_star_matches_leading_dot(self) -> None:
        self.assertTrue(match_glob("*", ".hidden"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/x/y/z/a.py"))

    def test_recursive_leading_and_trailing(self) -> None:
        self.assertTrue(match_glob("**/a.py", "a.py"))
        self.assertTrue(match_glob("**/a.py", "p/q/a.py"))
        self.assertTrue(match_glob("src/**", "src/a/b"))
        self.assertFalse(match_glob("src/**", "other/a"))

    def test_recursive_alone_matches_everything(self) -> None:
        self.assertTrue(match_glob("**", "a/b/c"))
        self.assertTrue(match_glob("**", "a"))

    def test_recursive_does_not_match_prefix_only(self) -> None:
        self.assertFalse(match_glob("src/**/a.py", "src/a.pyc"))
        self.assertFalse(match_glob("src/a", "src/a/b"))

    def test_path_longer_than_pattern(self) -> None:
        self.assertFalse(match_glob("a/b", "a/b/c"))

    def test_star_does_not_match_empty_segment_name_mismatch(self) -> None:
        self.assertFalse(match_glob("a/*/c", "a/c"))

    def test_match_glob_rejects_negated_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("!a.py", "a.py")

    def test_match_glob_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            match_glob(None, "a.py")  # type: ignore[arg-type]

    def test_match_glob_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            match_glob("*", b"a.py")  # type: ignore[arg-type]

    def test_match_glob_rejects_wildcard_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("*", "a*.py")


class TestPathGlob(unittest.TestCase):
    PATHS = ["src/a.py", "src/pkg/b.py", "docs/readme.md", "README.md"]

    def test_positive_rules_select_matches(self) -> None:
        self.assertEqual(path_glob(["src/**"], self.PATHS), ["src/a.py", "src/pkg/b.py"])

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], self.PATHS), [])

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []), [])

    def test_unmatched_paths_are_not_selected(self) -> None:
        self.assertEqual(path_glob(["*.py"], ["a.py", "b.md"]), ["a.py"])

    def test_negation_removes_earlier_match(self) -> None:
        self.assertEqual(path_glob(["**", "!docs/**"], self.PATHS), ["README.md", "src/a.py", "src/pkg/b.py"])

    def test_later_positive_rule_reincludes(self) -> None:
        self.assertEqual(path_glob(["**", "!**/*.md", "README.md"], self.PATHS), ["README.md", "src/a.py", "src/pkg/b.py"])

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(path_glob(["!src/a.py", "src/*.py"], ["src/a.py"]), ["src/a.py"])
        self.assertEqual(path_glob(["src/*.py", "!src/a.py"], ["src/a.py"]), [])

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!src/**"], self.PATHS), [])

    def test_output_sorted_regardless_of_input_order(self) -> None:
        forward = path_glob(["**"], self.PATHS)
        backward = path_glob(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward, sorted(self.PATHS))

    def test_sort_is_codepoint_order(self) -> None:
        self.assertEqual(path_glob(["**"], ["b", "B", "a"]), ["B", "a", "b"])

    def test_duplicate_paths_deduplicated(self) -> None:
        self.assertEqual(path_glob(["*.py"], ["a.py", "a.py"]), ["a.py"])

    def test_accepts_tuples_and_generators(self) -> None:
        self.assertEqual(path_glob(("*.py",), (p for p in ["a.py", "b.md"])), ["a.py"])

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("**"), GlobRule("docs/**", negated=True)]
        self.assertEqual(path_glob(rules, self.PATHS), ["README.md", "src/a.py", "src/pkg/b.py"])

    def test_rejects_string_as_rules(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("**", self.PATHS)  # type: ignore[arg-type]

    def test_rejects_string_as_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], "a.py")  # type: ignore[arg-type]

    def test_rejects_none_rules_and_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(None, self.PATHS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["**"], None)  # type: ignore[arg-type]

    def test_rejects_non_str_rule_element(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**", 5], self.PATHS)  # type: ignore[list-item]

    def test_rejects_list_element_in_rules_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([["**"]], self.PATHS)  # type: ignore[list-item]

    def test_rejects_non_str_path_element(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], ["a.py", ["b.py"]])  # type: ignore[list-item]

    def test_rejects_none_path_element(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], [None])  # type: ignore[list-item]

    def test_rejects_non_iterable_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], 42)  # type: ignore[arg-type]

    def test_rejects_empty_string_rule(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([""], self.PATHS)

    def test_rejects_bare_negation_rule(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["!"], self.PATHS)

    def test_rejects_double_negation(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["!!a"], self.PATHS)

    def test_rejects_malformed_rule_even_when_no_path_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["../x"], [])

    def test_rejects_empty_path_entry(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], [""])

    def test_rejects_traversal_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["src/../../etc/passwd"])

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["/etc/passwd"])

    def test_rejects_glob_characters_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a*b"])


class TestValidation(unittest.TestCase):
    def test_validate_pattern_returns_input(self) -> None:
        self.assertEqual(validate_pattern("src/**/*.py"), "src/**/*.py")

    def test_validate_path_returns_input(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")

    def test_validate_path_rejects_recursive_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/**")

    def test_validate_pattern_rejects_leading_negation(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("!src")

    def test_rejects_dot_segments(self) -> None:
        for bad in ["./a.py", "a/./b.py"]:
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_dotdot_segment_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a/../b")

    def test_rejects_empty_segments(self) -> None:
        for bad in ["a//b", "a/", "/"]:
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_absolute_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("/src/*.py")

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src\\a.py")
        with self.assertRaises(PathGlobError):
            validate_pattern("src\\*.py")

    def test_rejects_control_characters(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")
        with self.assertRaises(PathGlobError):
            validate_path("a\nb")
        with self.assertRaises(PathGlobError):
            validate_pattern("a\x7fb")

    def test_rejects_partial_recursive_segment(self) -> None:
        for bad in ["a**", "**b", "a**b/c"]:
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_rejects_non_str_validation_inputs(self) -> None:
        for bad in [None, 1, b"a", ["a"], 1.5]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    validate_pattern(bad)
                with self.assertRaises(TypeError):
                    validate_path(bad)

    def test_path_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestCompileRule(unittest.TestCase):
    def test_plain_pattern(self) -> None:
        self.assertEqual(compile_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_pattern(self) -> None:
        self.assertEqual(compile_rule("!src/**"), GlobRule("src/**", negated=True))

    def test_glob_rule_passthrough(self) -> None:
        rule = GlobRule("a.py")
        self.assertIs(compile_rule(rule), rule)

    def test_rejects_non_str_non_rule(self) -> None:
        with self.assertRaises(TypeError):
            compile_rule(3)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_default_not_negated(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_matches_method(self) -> None:
        self.assertTrue(GlobRule("*.py").matches("a.py"))
        self.assertFalse(GlobRule("*.py", negated=True).matches("a.md"))

    def test_rejects_bad_pattern_type(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(None)  # type: ignore[arg-type]

    def test_rejects_bad_negated_type(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_rejects_invalid_pattern_value(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../a")
        with self.assertRaises(PathGlobError):
            GlobRule("!a")


if __name__ == "__main__":
    unittest.main()
