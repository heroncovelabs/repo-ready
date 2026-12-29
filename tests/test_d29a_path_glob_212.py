import unittest

from repo_ready.d29a_path_glob_212 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestMatchPathBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("a/b.txt", "a/b.txt"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("a/b.txt", "a/c.txt"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/main.py"))
        self.assertTrue(match_path("src/*.py", "src/.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/main.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_path("file?.txt", "file1.txt"))
        self.assertFalse(match_path("file?.txt", "file12.txt"))
        self.assertFalse(match_path("a?b", "a/b"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_path("log[0-9].txt", "log7.txt"))
        self.assertFalse(match_path("log[0-9].txt", "logx.txt"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_path_longer_than_pattern_does_not_match(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("a/**/b.txt", "a/b.txt"))

    def test_double_star_matches_one_segment(self) -> None:
        self.assertTrue(match_path("a/**/b.txt", "a/x/b.txt"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("a/**/b.txt", "a/x/y/z/b.txt"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/conftest.py", "conftest.py"))
        self.assertTrue(match_path("**/conftest.py", "tests/unit/conftest.py"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b/c.py"))
        self.assertTrue(match_path("src/**", "src"))

    def test_lone_double_star_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "x"))
        self.assertTrue(match_path("**", "x/y/z"))

    def test_double_star_does_not_match_other_prefix(self) -> None:
        self.assertFalse(match_path("a/**/b.txt", "c/x/b.txt"))

    def test_double_star_inside_segment_acts_as_star(self) -> None:
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "a/xb"))

    def test_multiple_double_stars(self) -> None:
        self.assertTrue(match_path("**/src/**/*.py", "pkg/src/x/y/m.py"))
        self.assertFalse(match_path("**/src/**/*.py", "pkg/src/x/y/m.txt"))


class TestSelectPaths(unittest.TestCase):
    def test_empty_rules_select_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a.py"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_tuple_inputs_accepted(self) -> None:
        self.assertEqual(select_paths(("*.py",), ("a.py", "b.txt")), ("a.py",))

    def test_unmatched_paths_are_excluded(self) -> None:
        self.assertEqual(select_paths(["*.py"], ["a.txt"]), ())

    def test_negation_removes_earlier_match(self) -> None:
        result = select_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_positive_rule_readds_path(self) -> None:
        result = select_paths(["**/*.py", "!gen/**", "gen/keep.py"], ["gen/a.py", "gen/keep.py"])
        self.assertEqual(result, ("gen/keep.py",))

    def test_negation_before_positive_has_no_effect(self) -> None:
        result = select_paths(["!a.py", "*.py"], ["a.py"])
        self.assertEqual(result, ("a.py",))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!*.py"], ["a.py"]), ())

    def test_glob_rule_objects_accepted(self) -> None:
        rules = [GlobRule("**/*.py"), GlobRule("x.py", negated=True)]
        self.assertEqual(select_paths(rules, ["x.py", "y.py"]), ("y.py",))

    def test_output_sorted_and_unique(self) -> None:
        result = select_paths(["**"], ["b/z", "a", "b/a", "a", "B"])
        self.assertEqual(result, ("B", "a", "b/a", "b/z"))

    def test_output_independent_of_input_order(self) -> None:
        first = select_paths(["**"], ["c", "a", "b"])
        second = select_paths(["**"], ["b", "c", "a"])
        self.assertEqual(first, second)
        self.assertEqual(first, ("a", "b", "c"))

    def test_output_is_tuple(self) -> None:
        self.assertIsInstance(select_paths(["**"], ["a"]), tuple)

    def test_unicode_paths(self) -> None:
        self.assertEqual(select_paths(["docs/*.md"], ["docs/café.md"]), ("docs/café.md",))


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/**"), GlobRule("src/**", negated=True))

    def test_bare_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!a")

    def test_non_str_rule_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(b"a")  # type: ignore[arg-type]


class TestGlobRuleValidation(unittest.TestCase):
    def test_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_pattern_validated(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")

    def test_pattern_with_bang_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("!x")


class TestTraversalRejection(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "a/../b")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a/../**", "a/b")

    def test_leading_parent_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["../etc/passwd"])

    def test_dot_segment_rejected_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("./a")

    def test_dot_segment_rejected_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a/./b")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("/**")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\\..\\b")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")

    def test_dotfile_name_is_not_traversal(self) -> None:
        self.assertEqual(validate_path("..hidden"), "..hidden")
        self.assertEqual(validate_path(".config/x"), ".config/x")


class TestInvalidInputs(unittest.TestCase):
    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_empty_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a//b")

    def test_trailing_slash_rejected_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/")

    def test_pattern_non_str_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",), {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    validate_pattern(bad)

    def test_path_non_str_rejected(self) -> None:
        for bad in (None, 1, 1.5, b"a", ["a"], ("a",), True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    validate_path(bad)

    def test_match_path_validates_both_arguments(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_select_paths_rules_must_be_list_or_tuple(self) -> None:
        for bad in ("*.py", None, {"*.py"}, b"*.py"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    select_paths(bad, ["a.py"])  # type: ignore[arg-type]

    def test_select_paths_rule_items_must_be_str_or_glob_rule(self) -> None:
        for bad in (None, 1, ["*.py"], ("*.py",)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    select_paths([bad], ["a.py"])  # type: ignore[list-item]

    def test_select_paths_rule_value_errors(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([""], ["a"])
        with self.assertRaises(PathGlobError):
            select_paths(["!"], ["a"])

    def test_select_paths_paths_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], None)  # type: ignore[arg-type]

    def test_select_paths_rejects_bad_path_even_if_unmatched(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["*.py"], ["a.txt", "../evil.py"])

    def test_select_paths_rejects_non_str_path_items(self) -> None:
        for bad in (None, 1, ["a"], ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    select_paths(["**"], ["a", bad])  # type: ignore[list-item]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_identical(self) -> None:
        rules = ["**/*.py", "!tests/**"]
        paths = ["pkg/a.py", "tests/t.py", "b.py"]
        self.assertEqual(select_paths(rules, paths), select_paths(rules, paths))

    def test_deep_path_does_not_recurse_out(self) -> None:
        deep = "/".join(["d"] * 2000) + "/f.py"
        self.assertTrue(match_path("**/f.py", deep))


if __name__ == "__main__":
    unittest.main()
