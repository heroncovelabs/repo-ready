import dataclasses
import unittest

from repo_ready.d28f_path_glob_042 import (
    MAX_TEXT_LENGTH,
    GlobError,
    GlobRule,
    TraversalError,
    glob_match,
    match_paths,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestLiteralAndWildcards(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("a/b.txt", "a/b.txt"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(glob_match("a/b.txt", "a/c.txt"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(glob_match("*.py", "main.py"))
        self.assertTrue(glob_match("src/*.py", "src/x.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_match("*.py", "src/main.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(glob_match("a*b", "ab"))

    def test_question_matches_exactly_one_char(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "abbc"))

    def test_question_does_not_match_slash(self) -> None:
        self.assertFalse(glob_match("a?b", "a/b"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(glob_match("abcdef", "abc"))

    def test_path_longer_than_pattern(self) -> None:
        self.assertFalse(glob_match("abc", "abcdef"))

    def test_star_backtracking(self) -> None:
        self.assertTrue(glob_match("*a*b*c", "xxaxxbxxc"))
        self.assertFalse(glob_match("*a*b*c", "xxaxxbxx"))


class TestBrackets(unittest.TestCase):
    def test_set_matches_member(self) -> None:
        self.assertTrue(glob_match("file[abc].txt", "fileb.txt"))
        self.assertFalse(glob_match("file[abc].txt", "filed.txt"))

    def test_range_matches(self) -> None:
        self.assertTrue(glob_match("v[0-9].md", "v7.md"))
        self.assertFalse(glob_match("v[0-9].md", "va.md"))

    def test_negated_set_bang(self) -> None:
        self.assertTrue(glob_match("x[!0-9]", "xa"))
        self.assertFalse(glob_match("x[!0-9]", "x5"))

    def test_negated_set_caret(self) -> None:
        self.assertTrue(glob_match("x[^0-9]", "xa"))
        self.assertFalse(glob_match("x[^0-9]", "x5"))

    def test_closing_bracket_first_is_literal(self) -> None:
        self.assertTrue(glob_match("a[]]", "a]"))

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("a[bc")

    def test_empty_bracket_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("a[!]")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("a[z-a]")


class TestEscapes(unittest.TestCase):
    def test_escaped_star_is_literal(self) -> None:
        self.assertTrue(glob_match(r"a\*b", "a*b"))
        self.assertFalse(glob_match(r"a\*b", "axb"))

    def test_escaped_question_is_literal(self) -> None:
        self.assertTrue(glob_match(r"a\?", "a?"))
        self.assertFalse(glob_match(r"a\?", "ab"))

    def test_dangling_escape_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("abc\\")


class TestGlobstar(unittest.TestCase):
    def test_globstar_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("a/**/b", "a/b"))

    def test_globstar_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("a/**/b", "a/x/y/z/b"))

    def test_globstar_leading(self) -> None:
        self.assertTrue(glob_match("**/*.py", "x/y/z.py"))
        self.assertTrue(glob_match("**/*.py", "z.py"))

    def test_globstar_alone_matches_any_visible_path(self) -> None:
        self.assertTrue(glob_match("**", "a"))
        self.assertTrue(glob_match("**", "a/b/c"))

    def test_globstar_trailing_matches_zero_or_more(self) -> None:
        self.assertTrue(glob_match("a/**", "a/x/y"))
        self.assertTrue(glob_match("a/**", "a"))

    def test_globstar_must_be_whole_segment(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("a**b")
        with self.assertRaises(GlobError):
            validate_pattern("***")

    def test_single_star_does_not_span_segments(self) -> None:
        self.assertFalse(glob_match("a/*/b", "a/x/y/b"))

    def test_globstar_does_not_match_hidden_segment(self) -> None:
        self.assertFalse(glob_match("**/x", ".hidden/x"))
        self.assertFalse(glob_match("a/**/c", "a/.git/c"))

    def test_globstar_does_not_consume_hidden_then_continue(self) -> None:
        self.assertFalse(glob_match("**/c", "a/.b/c"))


class TestHiddenFiles(unittest.TestCase):
    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(glob_match("*", ".env"))
        self.assertFalse(glob_match("?env", ".env"))

    def test_literal_dot_pattern_matches_hidden(self) -> None:
        self.assertTrue(glob_match(".*", ".env"))
        self.assertTrue(glob_match(".env", ".env"))

    def test_star_matches_dot_inside_name(self) -> None:
        self.assertTrue(glob_match("a*", "a.b"))


class TestMatchPaths(unittest.TestCase):
    def test_returns_sorted_unique_matches(self) -> None:
        result = match_paths("*.py", ["b.py", "a.py", "b.py", "c.txt"])
        self.assertEqual(result, ("a.py", "b.py"))

    def test_empty_path_collection(self) -> None:
        self.assertEqual(match_paths("*", []), ())

    def test_no_match_returns_empty_tuple(self) -> None:
        self.assertEqual(match_paths("*.rs", ["a.py"]), ())

    def test_sort_is_code_point_order(self) -> None:
        self.assertEqual(match_paths("*", ["b", "B", "a"]), ("B", "a", "b"))

    def test_generator_input(self) -> None:
        self.assertEqual(match_paths("*", (p for p in ["y", "x"])), ("x", "y"))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(match_paths("*", ["a"]), tuple)

    def test_invalid_pattern_raises(self) -> None:
        with self.assertRaises(GlobError):
            match_paths("", ["a"])

    def test_string_instead_of_collection_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_paths("*", "abc")

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_paths("*", ["a", ["b"]])  # type: ignore[list-item]


class TestSelectPaths(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["a", "b"], []), ())

    def test_include_rules(self) -> None:
        self.assertEqual(select_paths(["a.py", "b.txt"], ["*.py"]), ("a.py",))

    def test_negation_excludes_later(self) -> None:
        result = select_paths(["src/a.py", "src/gen/b.py"], ["src/**", "!src/gen/**"])
        self.assertEqual(result, ("src/a.py",))

    def test_negation_then_reinclude(self) -> None:
        rules = ["**/*.py", "!**/*.py", "keep.py"]
        self.assertEqual(select_paths(["x.py", "keep.py"], rules), ("keep.py",))

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(select_paths(["a"], ["!a", "a"]), ("a",))
        self.assertEqual(select_paths(["a"], ["a", "!a"]), ())

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["a"], ["!a"]), ())

    def test_escaped_bang_is_literal(self) -> None:
        self.assertEqual(select_paths(["!important", "x"], [r"\!important"]), ("!important",))

    def test_glob_rule_objects_accepted(self) -> None:
        rules = [GlobRule("*.md"), GlobRule("README.md", negated=True)]
        self.assertEqual(select_paths(["a.md", "README.md"], rules), ("a.md",))

    def test_selected_output_sorted_and_unique(self) -> None:
        result = select_paths(["z", "a", "a", "m"], ["*"])
        self.assertEqual(result, ("a", "m", "z"))

    def test_deterministic_across_input_order(self) -> None:
        first = select_paths(["c", "a", "b"], ["*", "!b"])
        second = select_paths(["b", "c", "a"], ["*", "!b"])
        self.assertEqual(first, second)
        self.assertEqual(first, ("a", "c"))

    def test_rule_with_wrong_type_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], [42])  # type: ignore[list-item]

    def test_rules_as_single_string_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], "*")

    def test_paths_as_single_string_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths("a", ["*"])

    def test_bare_bang_rule_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], ["!"])


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_bang_stays_pattern(self) -> None:
        self.assertEqual(parse_rule(r"\!x"), GlobRule(r"\!x", negated=False))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_empty_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")


class TestGlobRuleValidation(unittest.TestCase):
    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_negated_none_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule(b"a")  # type: ignore[arg-type]

    def test_pattern_validated(self) -> None:
        with self.assertRaises(TraversalError):
            GlobRule("../a")


class TestTraversalRejection(unittest.TestCase):
    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            validate_pattern("/etc/*")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            validate_path("/etc/passwd")

    def test_dotdot_in_pattern_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            validate_pattern("a/../b")

    def test_dotdot_in_path_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            glob_match("**", "a/../b")

    def test_dotdot_in_select_paths_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            select_paths(["ok", "../escape"], ["*"])

    def test_dotdot_in_rule_rejected(self) -> None:
        with self.assertRaises(TraversalError):
            select_paths(["a"], ["!../x"])

    def test_traversal_is_glob_error(self) -> None:
        self.assertTrue(issubclass(TraversalError, GlobError))

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a/./b")

    def test_dotdot_inside_name_is_fine(self) -> None:
        self.assertEqual(validate_path("a..b/c"), "a..b/c")


class TestMalformedInput(unittest.TestCase):
    def test_empty_pattern(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("")

    def test_empty_path(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("")

    def test_empty_segment_double_slash(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a/")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a\x00b")

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match(b"*", "a")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            glob_match("*", b"a")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            glob_match("*", None)  # type: ignore[arg-type]

    def test_list_pattern_rejected_without_type_error(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern(["a"])  # type: ignore[arg-type]

    def test_int_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path(0)  # type: ignore[arg-type]

    def test_str_subclass_rejected(self) -> None:
        class Sneaky(str):
            pass

        with self.assertRaises(GlobError):
            validate_path(Sneaky("a"))

    def test_path_with_empty_name_in_select_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([""], ["*"])

    def test_non_string_in_select_paths_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([1], ["*"])  # type: ignore[list-item]

    def test_none_paths_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(None, ["*"])  # type: ignore[arg-type]

    def test_none_rules_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], None)  # type: ignore[arg-type]

    def test_non_iterable_paths_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(5, ["*"])  # type: ignore[arg-type]

    def test_non_iterable_rules_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], 5)  # type: ignore[arg-type]

    def test_zero_is_not_empty_collection(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], 0)  # type: ignore[arg-type]

    def test_false_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path(False)  # type: ignore[arg-type]

    def test_overlong_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("a" * (MAX_TEXT_LENGTH + 1))

    def test_max_length_pattern_accepted(self) -> None:
        self.assertEqual(validate_pattern("a" * MAX_TEXT_LENGTH), "a" * MAX_TEXT_LENGTH)

    def test_overlong_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a" * (MAX_TEXT_LENGTH + 1))

    def test_empty_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("a//b")

    def test_leading_dot_slash_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_pattern("./a")

    def test_all_error_types_are_value_errors(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestBoundaries(unittest.TestCase):
    def test_single_char_path(self) -> None:
        self.assertTrue(glob_match("?", "a"))

    def test_deep_path_no_recursion_error(self) -> None:
        path = "/".join(["d"] * 1500)
        self.assertTrue(glob_match("**", path))
        self.assertTrue(glob_match("**/" + "d/" * 0 + "d", path))
        self.assertFalse(glob_match("d/" * 1499 + "x", path))

    def test_many_globstars_do_not_blow_up(self) -> None:
        pattern = "/".join(["**"] * 50) + "/z"
        self.assertTrue(glob_match(pattern, "a/b/c/z"))
        self.assertFalse(glob_match(pattern, "a/b/c/y"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(glob_match("README.md", "readme.md"))


if __name__ == "__main__":
    unittest.main()
