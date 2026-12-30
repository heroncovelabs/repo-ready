import unittest

from repo_ready.d30b_path_glob_012 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestMatchPathHappy(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))

    def test_question_does_not_match_slash(self) -> None:
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_set(self) -> None:
        self.assertTrue(match_path("file[12].txt", "file2.txt"))
        self.assertFalse(match_path("file[12].txt", "file3.txt"))

    def test_bracket_negated_set(self) -> None:
        self.assertTrue(match_path("file[!12].txt", "file3.txt"))
        self.assertFalse(match_path("file[!12].txt", "file1.txt"))

    def test_bracket_set_containing_closing_bracket(self) -> None:
        self.assertTrue(match_path("x[]]", "x]"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_recursive_leading(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "p/q/a.py"))

    def test_recursive_trailing_matches_subtree(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b.py"))
        self.assertTrue(match_path("src/**", "src"))

    def test_recursive_alone_matches_everything(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))

    def test_recursive_does_not_match_other_prefix(self) -> None:
        self.assertFalse(match_path("src/**/a.py", "lib/a.py"))

    def test_star_inside_recursive_segments(self) -> None:
        self.assertTrue(match_path("**/test_*.py", "tests/unit/test_x.py"))
        self.assertFalse(match_path("**/test_*.py", "tests/unit/x.py"))


class TestMatchPathInvalidInput(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path(["a"], "a")

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", ["a"])

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path(b"a", "a")
        with self.assertRaises(PathGlobError):
            match_path("a", b"a")

    def test_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path(None, "a")
        with self.assertRaises(PathGlobError):
            match_path("a", None)

    def test_bool_rejected_as_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", True)

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_trailing_newline_in_path_is_not_a_match(self) -> None:
        self.assertFalse(match_path("a", "a\n"))

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")


class TestTraversalRejection(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("../etc/passwd")

    def test_embedded_parent_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/../../x")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("src/../*", "src/a")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("/src/*")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("./a")

    def test_double_slash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/")

    def test_select_paths_rejects_traversal_in_candidates(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["ok.py", "../secret"])


class TestPatternValidation(unittest.TestCase):
    def test_recursive_must_be_whole_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("src/a**/b")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("file[12.txt")

    def test_bracket_only_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("[")

    def test_leading_bang_rejected_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("!a")

    def test_valid_pattern_returned_unchanged(self) -> None:
        self.assertEqual(validate_pattern("src/**/*.py"), "src/**/*.py")


class TestGlobRule(unittest.TestCase):
    def test_defaults_to_not_negated(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_negated_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]

    def test_invalid_pattern_rejected_at_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")

    def test_parse_rule_plain(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", negated=False))

    def test_parse_rule_negated(self) -> None:
        self.assertEqual(parse_rule("!src/*.py"), GlobRule("src/*.py", negated=True))

    def test_parse_rule_rejects_non_str(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule(GlobRule("a"))  # type: ignore[arg-type]

    def test_parse_rule_rejects_bare_bang(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_parse_rule_rejects_double_bang(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!a")


class TestSelectPaths(unittest.TestCase):
    def test_empty_rules_select_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a", "b"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_no_match_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["*.md"], ["a.py"]), ())

    def test_basic_selection(self) -> None:
        self.assertEqual(select_paths(["src/**/*.py"], ["src/a.py", "lib/b.py", "src/x/c.py"]), ("src/a.py", "src/x/c.py"))

    def test_negation_excludes_after_include(self) -> None:
        result = select_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_include_reincludes_after_negation(self) -> None:
        result = select_paths(["**", "!*.log", "keep.log"], ["a.log", "keep.log", "b.py"])
        self.assertEqual(result, ("b.py", "keep.log"))

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!a"], ["a", "b"]), ())

    def test_order_matters_for_negation(self) -> None:
        self.assertEqual(select_paths(["!a", "**"], ["a"]), ("a",))
        self.assertEqual(select_paths(["**", "!a"], ["a"]), ())

    def test_accepts_glob_rule_objects(self) -> None:
        result = select_paths((GlobRule("**"), GlobRule("a", negated=True)), ["a", "b"])
        self.assertEqual(result, ("b",))

    def test_mixed_rule_kinds(self) -> None:
        result = select_paths(("**", GlobRule("a", negated=True)), ["a", "b"])
        self.assertEqual(result, ("b",))

    def test_duplicates_collapsed(self) -> None:
        self.assertEqual(select_paths(["*"], ["a", "a", "b", "a"]), ("a", "b"))

    def test_output_sorted_regardless_of_input_order(self) -> None:
        first = select_paths(["**"], ["c", "a", "b"])
        second = select_paths(["**"], ["b", "c", "a"])
        self.assertEqual(first, ("a", "b", "c"))
        self.assertEqual(first, second)

    def test_output_is_tuple(self) -> None:
        self.assertIsInstance(select_paths(["**"], ["a"]), tuple)

    def test_accepts_set_of_paths(self) -> None:
        self.assertEqual(select_paths(["*"], {"b", "a"}), ("a", "b"))

    def test_accepts_generator_of_paths(self) -> None:
        self.assertEqual(select_paths(["*"], (p for p in ["b", "a"])), ("a", "b"))

    def test_sorting_is_codepoint_order(self) -> None:
        self.assertEqual(select_paths(["*"], ["b", "B", "a"]), ("B", "a", "b"))

    def test_rules_argument_must_be_sequence(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths("**", ["a"])

    def test_rules_argument_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(None, ["a"])

    def test_rules_argument_dict_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths({"**": True}, ["a"])

    def test_rule_element_wrong_type_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([42], ["a"])

    def test_rule_element_list_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([["**"]], ["a"])

    def test_invalid_rule_string_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["a**"], ["a"])

    def test_paths_argument_str_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], "abc")

    def test_paths_argument_bytes_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], b"abc")

    def test_paths_argument_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], None)

    def test_paths_argument_int_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], 5)

    def test_path_element_wrong_type_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["a", 1])

    def test_path_element_list_rejected_without_type_error(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], [["a"]])

    def test_path_element_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], [None])

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
