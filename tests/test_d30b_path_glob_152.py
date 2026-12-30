import unittest

from repo_ready.d30b_path_glob_152 import (
    GlobRule,
    PathGlobError,
    glob_match,
    match_paths,
    parse_rule,
    parse_rules,
)


class TestGlobMatch(unittest.TestCase):
    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(glob_match("*.py", "a.py"))
        self.assertFalse(glob_match("*.py", "a/b.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "a/c"))

    def test_literal_pattern_must_match_exactly(self) -> None:
        self.assertTrue(glob_match("src/app.py", "src/app.py"))
        self.assertFalse(glob_match("src/app.py", "src/app.pyc"))
        self.assertFalse(glob_match("src", "src/app.py"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("**/a.py", "a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("**/a.py", "x/y/z/a.py"))

    def test_double_star_in_middle(self) -> None:
        self.assertTrue(glob_match("a/**/b", "a/b"))
        self.assertTrue(glob_match("a/**/b", "a/x/y/b"))
        self.assertFalse(glob_match("a/**/b", "a/x/y/c"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(glob_match("src/**", "src/a/b.py"))
        self.assertFalse(glob_match("src/**", "other/a.py"))

    def test_lone_double_star_matches_any_path(self) -> None:
        self.assertTrue(glob_match("**", "x/y/z"))

    def test_double_star_inside_segment_acts_as_star(self) -> None:
        self.assertTrue(glob_match("a**b", "axxb"))
        self.assertFalse(glob_match("a**b", "a/xb"))

    def test_consecutive_double_stars_collapse(self) -> None:
        self.assertTrue(glob_match("a/**/**/b", "a/x/b"))

    def test_double_star_backtracks(self) -> None:
        self.assertTrue(glob_match("**/x/**/y.py", "p/x/q/x/y.py"))
        self.assertFalse(glob_match("**/x/**/y.py", "p/q/y.py"))

    def test_character_class(self) -> None:
        self.assertTrue(glob_match("[abc].txt", "b.txt"))
        self.assertFalse(glob_match("[abc].txt", "d.txt"))

    def test_character_class_range(self) -> None:
        self.assertTrue(glob_match("file[0-9].log", "file7.log"))
        self.assertFalse(glob_match("file[0-9].log", "fileX.log"))

    def test_negated_character_class(self) -> None:
        self.assertTrue(glob_match("[!a]x", "bx"))
        self.assertFalse(glob_match("[!a]x", "ax"))

    def test_caret_negated_character_class(self) -> None:
        self.assertTrue(glob_match("[^a]x", "bx"))
        self.assertFalse(glob_match("[^a]x", "ax"))

    def test_class_cannot_match_separator(self) -> None:
        self.assertFalse(glob_match("a[!x]b", "a/b"))

    def test_leading_bracket_is_literal_member(self) -> None:
        self.assertTrue(glob_match("[]]", "]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(glob_match("a+b(c).txt", "aab(c).txt"))

    def test_leading_dot_is_matched_by_wildcards(self) -> None:
        self.assertTrue(glob_match("*", ".hidden"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(glob_match("README.md", "readme.md"))

    def test_trailing_newline_is_rejected_not_ignored(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a.py", "a.py\n")
        with self.assertRaises(PathGlobError):
            glob_match("a.py\n", "a.py")


class TestPatternValidation(unittest.TestCase):
    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("", "a")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("*", "")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("/etc/*", "etc/x")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("*", "/etc/passwd")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("../*", "x")

    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("**", "a/../b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("**", "./a")
        with self.assertRaises(PathGlobError):
            glob_match("a/./b", "a/b")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a//b", "a/b")
        with self.assertRaises(PathGlobError):
            glob_match("a/b", "a/b/")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a\\b", "a/b")
        with self.assertRaises(PathGlobError):
            glob_match("a/b", "..\\x")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a", "a\x00")

    def test_newline_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a", "a\n")

    def test_unterminated_class_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("[abc", "a")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("[z-a]", "a")

    def test_empty_class_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("[!]", "a")

    def test_non_str_pattern_rejected(self) -> None:
        for bad in (None, 1, b"*", ["*"], ("*",)):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                glob_match(bad, "a")  # type: ignore[arg-type]

    def test_non_str_path_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                glob_match("a", bad)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_defaults_to_not_negated(self) -> None:
        rule = GlobRule("*.py")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("a.py"))

    def test_frozen(self) -> None:
        rule = GlobRule("*.py")
        with self.assertRaises(AttributeError):
            rule.pattern = "*.txt"  # type: ignore[misc]

    def test_invalid_pattern_rejected_at_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("[unterminated")

    def test_non_str_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(None)  # type: ignore[arg-type]

    def test_non_bool_negated_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_pattern_with_negation_prefix_is_literal_in_rule(self) -> None:
        rule = GlobRule("!x")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!x"))


class TestParseRule(unittest.TestCase):
    def test_plain_string_is_include(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_bang_prefix_is_negation(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_bang_alone_is_invalid(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_only_one_bang_is_stripped(self) -> None:
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", True))

    def test_glob_rule_passes_through(self) -> None:
        rule = GlobRule("a", True)
        self.assertIs(parse_rule(rule), rule)

    def test_wrong_type_rejected(self) -> None:
        for bad in (None, 3, b"a", ("a",), ["a"]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                parse_rule(bad)

    def test_parse_rules_preserves_order(self) -> None:
        rules = parse_rules(["a/**", "!a/b", "a/b/c"])
        self.assertEqual([r.negated for r in rules], [False, True, False])
        self.assertEqual([r.pattern for r in rules], ["a/**", "a/b", "a/b/c"])

    def test_parse_rules_accepts_empty_tuple(self) -> None:
        self.assertEqual(parse_rules(()), ())

    def test_parse_rules_rejects_bare_string(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rules("a/**")

    def test_parse_rules_rejects_non_sequence(self) -> None:
        for bad in (None, 1, {"a"}, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                parse_rules(bad)

    def test_parse_rules_reports_bad_record(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rules(["ok", None])

    def test_parse_rules_reports_invalid_pattern_record(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rules(["ok", "../escape"])


class TestMatchPaths(unittest.TestCase):
    def test_empty_rules_keep_nothing(self) -> None:
        self.assertEqual(match_paths([], ["a.py"]), ())

    def test_empty_paths_yield_empty_result(self) -> None:
        self.assertEqual(match_paths(["**"], []), ())

    def test_empty_paths_iterable_from_tuple(self) -> None:
        self.assertEqual(match_paths(("**",), ()), ())

    def test_unmatched_paths_are_dropped(self) -> None:
        self.assertEqual(match_paths(["*.py"], ["a.txt", "b.py"]), ("b.py",))

    def test_negation_removes_earlier_include(self) -> None:
        paths = ["src/a.py", "src/gen/x.py"]
        self.assertEqual(match_paths(["src/**", "!src/gen/**"], paths), ("src/a.py",))

    def test_later_include_restores_negated_path(self) -> None:
        paths = ["src/gen/keep.py", "src/gen/x.py"]
        rules = ["src/**", "!src/gen/**", "src/gen/keep.py"]
        self.assertEqual(match_paths(rules, paths), ("src/gen/keep.py",))

    def test_leading_negation_has_no_effect_without_prior_include(self) -> None:
        self.assertEqual(match_paths(["!a.py", "*.py"], ["a.py"]), ("a.py",))
        self.assertEqual(match_paths(["!a.py"], ["a.py"]), ())

    def test_order_matters(self) -> None:
        self.assertEqual(match_paths(["!a.py", "a.py"], ["a.py"]), ("a.py",))
        self.assertEqual(match_paths(["a.py", "!a.py"], ["a.py"]), ())

    def test_output_is_sorted_and_deduplicated(self) -> None:
        paths = ["z.py", "a/b.py", "a.py", "z.py", "a/b.py"]
        self.assertEqual(match_paths(["**"], paths), ("a.py", "a/b.py", "z.py"))

    def test_output_ignores_input_order(self) -> None:
        a = match_paths(["**"], ["b", "a", "c"])
        b = match_paths(["**"], ["c", "b", "a"])
        self.assertEqual(a, b)

    def test_output_is_tuple_of_str(self) -> None:
        result = match_paths(["**"], ["a"])
        self.assertIsInstance(result, tuple)
        self.assertTrue(all(type(item) is str for item in result))

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("src/gen/**", negated=True)]
        self.assertEqual(match_paths(rules, ["src/a", "src/gen/b"]), ("src/a",))

    def test_accepts_generator_of_paths(self) -> None:
        self.assertEqual(match_paths(["**"], (p for p in ["b", "a"])), ("a", "b"))

    def test_bare_string_paths_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**"], "a.py")

    def test_bytes_paths_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**"], b"a.py")

    def test_non_iterable_paths_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**"], None)
        with self.assertRaises(PathGlobError):
            match_paths(["**"], 5)

    def test_non_str_path_entry_rejected(self) -> None:
        for bad in (None, 1, ["a"], ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_paths(["**"], ["ok", bad])

    def test_traversal_path_entry_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**"], ["ok", "../etc/passwd"])

    def test_absolute_path_entry_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**"], ["/etc/passwd"])

    def test_empty_path_entry_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**"], [""])

    def test_bare_string_rules_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths("**", ["a"])

    def test_non_list_rules_rejected(self) -> None:
        for bad in (None, 3, {"**"}):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_paths(bad, ["a"])  # type: ignore[arg-type]

    def test_malformed_rule_record_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["**", None], ["a"])

    def test_invalid_rule_rejected_even_without_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["../x"], [])

    def test_invalid_pattern_rejected_even_without_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["[open"], [])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
