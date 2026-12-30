import dataclasses
import unittest

from repo_ready.d30b_path_glob_142 import (
    MAX_PATH_LENGTH,
    MAX_SEGMENT_LENGTH,
    GlobRule,
    PathGlobError,
    match_glob,
    parse_rule,
    path_glob,
)


class TestMatchGlobBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_glob("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_glob("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_glob("src/*.py", "src/a.py"))
        self.assertFalse(match_glob("*.py", ".py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_glob("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_glob("a?c", "abc"))
        self.assertFalse(match_glob("a?c", "ac"))

    def test_question_mark_does_not_match_slash(self) -> None:
        self.assertFalse(match_glob("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_glob("file[12].txt", "file2.txt"))
        self.assertFalse(match_glob("file[12].txt", "file3.txt"))

    def test_negated_bracket_class(self) -> None:
        self.assertTrue(match_glob("file[!12].txt", "file3.txt"))
        self.assertFalse(match_glob("file[!12].txt", "file1.txt"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_glob("README.md", "readme.md"))

    def test_leading_bang_is_literal_in_match_glob(self) -> None:
        self.assertTrue(match_glob("!keep.txt", "!keep.txt"))
        self.assertFalse(match_glob("!keep.txt", "keep.txt"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/a.py"))

    def test_double_star_matches_one_segment(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/pkg/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_glob("src/**/a.py", "src/x/y/z/a.py"))

    def test_double_star_trailing(self) -> None:
        self.assertTrue(match_glob("docs/**", "docs/a/b.md"))
        self.assertTrue(match_glob("docs/**", "docs"))

    def test_double_star_leading(self) -> None:
        self.assertTrue(match_glob("**/conftest.py", "conftest.py"))
        self.assertTrue(match_glob("**/conftest.py", "a/b/conftest.py"))

    def test_double_star_alone_matches_everything(self) -> None:
        self.assertTrue(match_glob("**", "a/b/c"))

    def test_double_star_does_not_match_wrong_suffix(self) -> None:
        self.assertFalse(match_glob("src/**/a.py", "src/a.txt"))

    def test_double_star_does_not_match_outside_prefix(self) -> None:
        self.assertFalse(match_glob("src/**", "tests/a.py"))

    def test_double_star_inside_segment_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("src/a**b", "src/axb")

    def test_double_star_does_not_descend_into_hidden_dirs(self) -> None:
        self.assertFalse(match_glob("**/*.py", ".venv/lib/x.py"))

    def test_double_star_does_not_match_hidden_segment(self) -> None:
        self.assertFalse(match_glob("src/**/a.py", "src/.cache/a.py"))

    def test_explicit_dot_pattern_matches_hidden(self) -> None:
        self.assertTrue(match_glob(".github/*.yml", ".github/ci.yml"))
        self.assertTrue(match_glob("**/.gitignore", "pkg/.gitignore"))

    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_glob("*", ".hidden"))
        self.assertTrue(match_glob("*", "visible"))

    def test_question_mark_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_glob("?hidden", ".hidden"))

    def test_bracket_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_glob("[.]hidden", ".hidden"))

    def test_consecutive_double_star_segments(self) -> None:
        self.assertTrue(match_glob("a/**/**/b", "a/x/b"))
        self.assertTrue(match_glob("a/**/**/b", "a/b"))

    def test_deep_path_does_not_hit_recursion_limit(self) -> None:
        depth = 1500
        path = "/".join(["d"] * depth) + "/x.txt"
        self.assertTrue(match_glob("**/x.txt", path))
        self.assertFalse(match_glob("**/y.txt", path))


class TestPathGlobNegation(unittest.TestCase):
    PATHS = ("a.py", "b.py", "docs/readme.md", "src/x.py", "src/y.txt")

    def test_positive_rule_selects_matches(self) -> None:
        self.assertEqual(path_glob(["*.py"], self.PATHS), ("a.py", "b.py"))

    def test_negated_rule_removes_earlier_match(self) -> None:
        self.assertEqual(path_glob(["**/*.py", "!src/**"], self.PATHS), ("a.py", "b.py"))

    def test_later_positive_rule_reincludes(self) -> None:
        result = path_glob(["**", "!src/**", "src/x.py"], self.PATHS)
        self.assertEqual(result, ("a.py", "b.py", "docs/readme.md", "src/x.py"))

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["!a.py", "*.py"], self.PATHS), ("a.py", "b.py"))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!*.py"], self.PATHS), ())

    def test_unmatched_path_is_not_selected(self) -> None:
        self.assertEqual(path_glob(["nothing/**"], self.PATHS), ())

    def test_glob_rule_objects_are_accepted(self) -> None:
        rules = [GlobRule("**"), GlobRule("src/**", negated=True)]
        self.assertEqual(
            path_glob(rules, self.PATHS), ("a.py", "b.py", "docs/readme.md")
        )

    def test_mixed_strings_and_rule_objects(self) -> None:
        rules = ["*.py", GlobRule("b.py", negated=True)]
        self.assertEqual(path_glob(rules, self.PATHS), ("a.py",))


class TestParseRule(unittest.TestCase):
    def test_plain_pattern(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_bang_prefix_is_negation(self) -> None:
        self.assertEqual(parse_rule("!src/**"), GlobRule("src/**", negated=True))

    def test_only_one_bang_is_stripped(self) -> None:
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", negated=True))

    def test_bang_alone_is_empty_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]


class TestDeterministicOrdering(unittest.TestCase):
    def test_result_is_sorted(self) -> None:
        self.assertEqual(path_glob(["*"], ["c", "a", "b"]), ("a", "b", "c"))

    def test_result_independent_of_input_order(self) -> None:
        forward = path_glob(["**"], ["x/1", "a", "x/0"])
        backward = path_glob(["**"], ["x/0", "a", "x/1"])
        self.assertEqual(forward, backward)

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(path_glob(["*"], ["a", "a", "b", "a"]), ("a", "b"))

    def test_uppercase_sorts_before_lowercase(self) -> None:
        self.assertEqual(path_glob(["*"], ["b", "A"]), ("A", "b"))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["*"], ["a"]), tuple)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], ["a", "b"]), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []), ())

    def test_empty_tuple_inputs(self) -> None:
        self.assertEqual(path_glob((), ()), ())

    def test_generator_of_paths_is_accepted(self) -> None:
        self.assertEqual(path_glob(["*"], (p for p in ["a", "b"])), ("a", "b"))

    def test_single_char_path(self) -> None:
        self.assertTrue(match_glob("?", "a"))

    def test_path_at_max_length_is_accepted(self) -> None:
        # 17 segments of 240 characters joined by '/' is exactly 4096 characters.
        path = "/".join(["a" * 240] * 17)
        self.assertEqual(len(path), 4096)
        self.assertEqual(path_glob(["**"], [path]), (path,))

    def test_path_over_max_length_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a" * (MAX_PATH_LENGTH + 1)])

    def test_segment_over_max_length_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a" * (MAX_SEGMENT_LENGTH + 1)])

    def test_segment_at_max_length_is_accepted(self) -> None:
        name = "a" * MAX_SEGMENT_LENGTH
        self.assertEqual(path_glob(["**"], [name]), (name,))


class TestTraversalRejection(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a/../b"])

    def test_leading_parent_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("**", "../etc/passwd")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("a/../b", "a/b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["./a"])

    def test_dot_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("a/./b")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["/etc/passwd"])

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("/etc/*")

    def test_backslash_separator_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a\\b"])

    def test_backslash_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("a\\*", "a*")

    def test_nul_byte_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a\x00b"])

    def test_newline_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a\nb"])

    def test_del_character_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a\x7fb"])

    def test_trailing_newline_is_not_accepted(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a.py\n"])


class TestMalformedRecords(unittest.TestCase):
    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], [""])

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_empty_match_glob_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("", "a")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a//b"])

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a/"])

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("file[abc")

    def test_unclosed_negated_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("file[!abc")

    def test_bracket_with_literal_close_first_is_valid(self) -> None:
        self.assertEqual(parse_rule("[]]").pattern, "[]]")

    def test_glob_syntax_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a*b"])

    def test_double_star_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a/**"])

    def test_rule_of_wrong_type_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([42], ["a"])  # type: ignore[list-item]

    def test_none_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([None], ["a"])  # type: ignore[list-item]

    def test_bytes_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([b"*"], ["a"])  # type: ignore[list-item]

    def test_list_rule_rejected_without_type_error(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([["*"]], ["a"])  # type: ignore[list-item]

    def test_rules_as_single_string_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob("*", ["a"])  # type: ignore[arg-type]

    def test_rules_as_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(None, ["a"])  # type: ignore[arg-type]

    def test_rules_as_dict_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob({"*": 1}, ["a"])  # type: ignore[arg-type]

    def test_paths_as_single_string_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], "abc")  # type: ignore[arg-type]

    def test_paths_as_bytes_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], b"abc")  # type: ignore[arg-type]

    def test_paths_as_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], None)  # type: ignore[arg-type]

    def test_paths_as_integer_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], 5)  # type: ignore[arg-type]

    def test_path_of_wrong_type_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], ["a", 1])  # type: ignore[list-item]

    def test_path_list_inside_paths_rejected_without_type_error(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], [["a", "b"]])  # type: ignore[list-item]

    def test_path_none_inside_paths_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], [None])  # type: ignore[list-item]

    def test_path_bool_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("*", True)  # type: ignore[arg-type]

    def test_match_glob_pattern_int_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob(7, "a")  # type: ignore[arg-type]

    def test_match_glob_path_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("*", None)  # type: ignore[arg-type]

    def test_parse_rule_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_parse_rule_bytes_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule(b"*")  # type: ignore[arg-type]


class TestGlobRuleValidation(unittest.TestCase):
    def test_valid_rule(self) -> None:
        rule = GlobRule("a/**", negated=True)
        self.assertEqual(rule.pattern, "a/**")
        self.assertTrue(rule.negated)

    def test_default_not_negated(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(None)  # type: ignore[arg-type]

    def test_pattern_must_be_valid(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_negated_must_not_be_none(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]

    def test_negated_must_not_be_string(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_invalid_rule_object_in_path_glob_rejected(self) -> None:
        bad = object.__new__(GlobRule)
        object.__setattr__(bad, "pattern", "")
        object.__setattr__(bad, "negated", False)
        with self.assertRaises(PathGlobError):
            path_glob([bad], ["a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
