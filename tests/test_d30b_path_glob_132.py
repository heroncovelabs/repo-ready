import unittest

from repo_ready.d30b_path_glob_132 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    match_path,
    parse_rule,
    path_glob,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[!0-9].txt", "file7.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "p/q/a.py"))

    def test_trailing_double_star_matches_directory_itself(self) -> None:
        self.assertTrue(match_path("src/**", "src"))
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertFalse(match_path("src/**", "other/a"))

    def test_double_star_inside_segment_is_single_star(self) -> None:
        self.assertTrue(match_path("a**b", "axyzb"))
        self.assertFalse(match_path("a**b", "a/x/b"))

    def test_double_star_only_matches_when_remaining_segments_fit(self) -> None:
        self.assertFalse(match_path("a/**/b/c", "a/b"))
        self.assertTrue(match_path("a/**/b/c", "a/b/c"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(match_path("**/**/x", "p/q/x"))

    def test_path_longer_than_pattern_fails(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("SRC/a.py", "src/a.py"))

    def test_dotfiles_match_star(self) -> None:
        self.assertTrue(match_path("*", ".env"))

    def test_match_path_rejects_negated_pattern(self) -> None:
        with self.assertRaises(GlobError):
            match_path("!src/a.py", "src/a.py")

    def test_match_path_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            match_path(["a"], "a")  # type: ignore[arg-type]

    def test_match_path_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", b"a")  # type: ignore[arg-type]


class TestParseRule(unittest.TestCase):
    def test_plain_rule_is_not_negated(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_bang_prefix_negates(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_bang_alone_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_double_bang_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!!a")

    def test_non_str_rule_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]


class TestGlobRuleValidation(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern=["a"])  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_negated_zero_is_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=0)  # type: ignore[arg-type]

    def test_pattern_with_bang_prefix_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("!a")

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("")

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestPathGlobSelection(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], ["a.py"]), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []), ())

    def test_positive_rules_select_union(self) -> None:
        self.assertEqual(
            path_glob(["*.py", "*.md"], ["a.py", "b.md", "c.txt"]),
            ("a.py", "b.md"),
        )

    def test_unmatched_paths_are_not_selected(self) -> None:
        self.assertEqual(path_glob(["src/*.py"], ["docs/a.py"]), ())

    def test_negation_excludes_matches(self) -> None:
        self.assertEqual(
            path_glob(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"]),
            ("src/a.py",),
        )

    def test_later_positive_rule_reincludes(self) -> None:
        self.assertEqual(
            path_glob(["**", "!src/**", "src/keep.py"], ["src/a.py", "src/keep.py"]),
            ("src/keep.py",),
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["!a.py", "*.py"], ["a.py"]), ("a.py",))

    def test_only_negated_rules_select_nothing(self) -> None:
        self.assertEqual(path_glob(["!a.py"], ["a.py", "b.py"]), ())

    def test_glob_rule_objects_are_accepted(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("src/x.py", negated=True)]
        self.assertEqual(path_glob(rules, ["src/x.py", "src/y.py"]), ("src/y.py",))

    def test_mixed_str_and_rule_objects(self) -> None:
        rules = ["src/**", GlobRule("src/x.py", negated=True)]
        self.assertEqual(path_glob(rules, ["src/x.py", "src/y.py"]), ("src/y.py",))

    def test_tuple_of_rules_is_accepted(self) -> None:
        self.assertEqual(path_glob(("*.py",), ("a.py",)), ("a.py",))

    def test_generator_of_paths_is_accepted(self) -> None:
        self.assertEqual(path_glob(["*"], (p for p in ["b", "a"])), ("a", "b"))

    def test_set_of_paths_is_accepted(self) -> None:
        self.assertEqual(path_glob(["*"], {"only"}), ("only",))

    def test_duplicate_paths_are_reported_once(self) -> None:
        self.assertEqual(path_glob(["*"], ["a", "a", "a"]), ("a",))

    def test_output_is_sorted_by_codepoint(self) -> None:
        self.assertEqual(
            path_glob(["*"], ["b", "B", "a", "_", "10", "2"]),
            ("10", "2", "B", "_", "a", "b"),
        )

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        first = path_glob(["**"], ["z/1", "a/2", "m"])
        second = path_glob(["**"], ["m", "z/1", "a/2"])
        self.assertEqual(first, second)
        self.assertEqual(first, ("a/2", "m", "z/1"))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["*"], ["a"]), tuple)

    def test_empty_negated_list_never_selects(self) -> None:
        self.assertEqual(path_glob(["**", "!**"], ["a", "b/c"]), ())

    def test_boundary_length_path_is_accepted(self) -> None:
        path = "a" * MAX_LENGTH
        self.assertEqual(path_glob(["*"], [path]), (path,))

    def test_path_segment_of_single_character(self) -> None:
        self.assertEqual(path_glob(["?"], ["a", "bb"]), ("a",))


class TestPathGlobRejectsBadRules(unittest.TestCase):
    def test_rules_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("*.py", ["a.py"])  # type: ignore[arg-type]

    def test_rules_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(None, ["a"])  # type: ignore[arg-type]

    def test_rules_dict_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob({"a": 1}, ["a"])  # type: ignore[arg-type]

    def test_rule_item_must_be_str_or_glob_rule(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*", ["nested"]], ["a"])  # type: ignore[list-item]

    def test_rule_item_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([None], ["a"])  # type: ignore[list-item]

    def test_empty_rule_string_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob([""], ["a"])

    def test_invalid_rule_is_rejected_even_without_paths(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["../x"], [])

    def test_invalid_rule_is_rejected_even_when_no_path_matches(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["a", "/abs"], ["b"])

    def test_bang_alone_rule_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["!"], ["a"])

    def test_rule_with_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["a.py\n"], ["a.py"])

    def test_rule_with_backslash_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["src\\a.py"], ["src/a.py"])

    def test_rule_over_max_length_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["a" * (MAX_LENGTH + 1)], [])


class TestPathGlobRejectsBadPaths(unittest.TestCase):
    def test_paths_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], "abc")  # type: ignore[arg-type]

    def test_paths_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], b"abc")  # type: ignore[arg-type]

    def test_paths_mapping_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], {"a": 1})  # type: ignore[arg-type]

    def test_paths_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], None)  # type: ignore[arg-type]

    def test_paths_integer_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], 3)  # type: ignore[arg-type]

    def test_path_item_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], ["a", ["b"]])  # type: ignore[list-item]

    def test_path_item_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], [b"a"])  # type: ignore[list-item]

    def test_empty_path_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*"], [""])

    def test_absolute_path_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["/etc/passwd"])

    def test_parent_traversal_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["src/../secret"])

    def test_leading_parent_traversal_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*"], ["../x"])

    def test_dot_segment_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["./a"])

    def test_double_slash_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a//b"])

    def test_trailing_slash_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a/"])

    def test_backslash_path_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["..\\secret"])

    def test_nul_character_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a\x00b"])

    def test_control_character_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a\tb"])

    def test_delete_character_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a\x7fb"])

    def test_newline_terminated_path_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a.py\n"])

    def test_unpaired_surrogate_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a\ud800"])

    def test_path_over_max_length_is_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["a" * (MAX_LENGTH + 1)])

    def test_invalid_path_is_rejected_even_when_no_rule_applies(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["nomatch"], ["../x"])

    def test_invalid_path_after_valid_ones_still_raises(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*"], ["ok", "../bad"])

    def test_unicode_path_is_accepted(self) -> None:
        self.assertEqual(path_glob(["*.md"], ["notes/ü.md"]), ())
        self.assertEqual(path_glob(["**/*.md"], ["notes/ü.md"]), ("notes/ü.md",))


class TestGlobErrorType(unittest.TestCase):
    def test_glob_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))

    def test_glob_error_message_names_the_problem(self) -> None:
        with self.assertRaisesRegex(GlobError, "absolute"):
            path_glob(["**"], ["/x"])


if __name__ == "__main__":
    unittest.main()
