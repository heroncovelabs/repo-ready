import dataclasses
import unittest

from repo_ready.d29a_path_glob_002 import (
    MAX_LENGTH,
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    path_glob,
)

FILES = ("a.py", "b.txt", "src/a.py", "src/pkg/x.py", "src/pkg/deep/y.py", ".hidden", "README")


class MatchPathHappy(unittest.TestCase):
    def test_literal_match(self):
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self):
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self):
        self.assertTrue(match_path("*.py", "a.py"))

    def test_star_does_not_cross_slash(self):
        self.assertFalse(match_path("*.py", "src/a.py"))

    def test_question_mark_matches_one_char(self):
        self.assertTrue(match_path("?.py", "a.py"))

    def test_question_mark_does_not_match_zero_chars(self):
        self.assertFalse(match_path("?.py", ".py"))

    def test_bracket_class(self):
        self.assertTrue(match_path("[ab].txt", "b.txt"))
        self.assertFalse(match_path("[ab].txt", "c.txt"))

    def test_matching_is_case_sensitive(self):
        self.assertFalse(match_path("readme", "README"))

    def test_star_matches_dotfile(self):
        self.assertTrue(match_path("*", ".hidden"))

    def test_recursive_zero_segments(self):
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_recursive_one_segment(self):
        self.assertTrue(match_path("src/**/a.py", "src/pkg/a.py"))

    def test_recursive_many_segments(self):
        self.assertTrue(match_path("src/**/y.py", "src/pkg/deep/y.py"))

    def test_leading_recursive(self):
        self.assertTrue(match_path("**/x.py", "src/pkg/x.py"))

    def test_trailing_recursive_matches_everything_below(self):
        self.assertTrue(match_path("src/**", "src/pkg/deep/y.py"))

    def test_trailing_recursive_matches_prefix_itself_with_zero_segments(self):
        self.assertTrue(match_path("src/**", "src"))

    def test_lone_recursive_matches_any_path(self):
        self.assertTrue(match_path("**", "a/b/c"))

    def test_recursive_does_not_match_wrong_tail(self):
        self.assertFalse(match_path("**/x.py", "src/pkg/y.py"))

    def test_embedded_double_star_acts_as_star(self):
        self.assertTrue(match_path("a**.py", "a.py"))
        self.assertFalse(match_path("a**.py", "a/b.py"))

    def test_pattern_longer_than_path(self):
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_path_longer_than_pattern(self):
        self.assertFalse(match_path("a/b", "a/b/c"))


class PathGlobHappy(unittest.TestCase):
    def test_single_positive_rule(self):
        self.assertEqual(path_glob(FILES, ["src/**/*.py"]),
                         ("src/a.py", "src/pkg/deep/y.py", "src/pkg/x.py"))

    def test_multiple_positive_rules_union(self):
        self.assertEqual(path_glob(["a.py", "b.txt", "c"], ["a.py", "b.txt"]), ("a.py", "b.txt"))

    def test_negation_removes_matches(self):
        self.assertEqual(path_glob(FILES, ["**/*.py", "!src/**"]), ("a.py",))

    def test_negation_then_reselect(self):
        self.assertEqual(path_glob(FILES, ["**", "!src/**", "src/a.py"]),
                         (".hidden", "README", "a.py", "b.txt", "src/a.py"))

    def test_rules_applied_in_order(self):
        self.assertEqual(path_glob(["a.py"], ["!a.py", "a.py"]), ("a.py",))

    def test_negation_only_rules_select_nothing(self):
        self.assertEqual(path_glob(["a.py"], ["!b.py"]), ())

    def test_glob_rule_objects_accepted(self):
        self.assertEqual(path_glob(FILES, [GlobRule("**/*.py"), GlobRule("a.py", negated=True)]),
                         ("src/a.py", "src/pkg/deep/y.py", "src/pkg/x.py"))

    def test_mixed_str_and_rule_objects(self):
        self.assertEqual(path_glob(["a.py", "b.txt"], ["*.py", GlobRule("a.py", negated=True)]), ())

    def test_output_is_sorted(self):
        self.assertEqual(path_glob(["z", "m", "a"], ["*"]), ("a", "m", "z"))

    def test_output_is_deduplicated(self):
        self.assertEqual(path_glob(["a", "a", "a"], ["a"]), ("a",))

    def test_order_of_input_paths_irrelevant(self):
        self.assertEqual(path_glob(["b", "a"], ["*"]), path_glob(["a", "b"], ["*"]))

    def test_accepts_any_iterable(self):
        self.assertEqual(path_glob(iter(["a", "b"]), (r for r in ["a"])), ("a",))

    def test_deterministic_across_calls(self):
        first = path_glob(FILES, ["**"])
        self.assertEqual(first, path_glob(FILES, ["**"]))


class PathGlobEdgeCases(unittest.TestCase):
    def test_no_paths_gives_empty(self):
        self.assertEqual(path_glob([], ["**"]), ())

    def test_no_rules_gives_empty(self):
        self.assertEqual(path_glob(["a"], []), ())

    def test_no_paths_and_no_rules(self):
        self.assertEqual(path_glob([], []), ())

    def test_rule_matching_nothing(self):
        self.assertEqual(path_glob(["a"], ["zzz"]), ())

    def test_max_length_path_accepted(self):
        path = "a" * MAX_LENGTH
        self.assertEqual(path_glob([path], ["*"]), (path,))

    def test_max_length_pattern_accepted(self):
        pattern = "a" * MAX_LENGTH
        self.assertTrue(match_path(pattern, "a" * MAX_LENGTH))

    def test_single_character_path(self):
        self.assertEqual(path_glob(["x"], ["?"]), ("x",))

    def test_path_with_glob_characters_is_literal_name(self):
        self.assertTrue(match_path("[*]", "*"))

    def test_star_only_matches_single_segment_in_long_path(self):
        self.assertEqual(path_glob(["a/b/c"], ["*"]), ())

    def test_dotfile_names_are_normal_segments(self):
        self.assertEqual(path_glob([".hidden", "a"], [".*"]), (".hidden",))

    def test_recursive_with_trailing_negation_clears_all(self):
        self.assertEqual(path_glob(FILES, ["**", "!**"]), ())

    def test_unicode_paths(self):
        self.assertEqual(path_glob(["café/ü.py"], ["café/*.py"]), ("café/ü.py",))


class ParseRule(unittest.TestCase):
    def test_plain_pattern(self):
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_pattern(self):
        self.assertEqual(parse_rule("!src/**"), GlobRule("src/**", negated=True))

    def test_str_round_trip(self):
        self.assertEqual(str(parse_rule("!a/*")), "!a/*")

    def test_empty_string_rejected(self):
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_bare_bang_rejected(self):
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_non_str_rejected(self):
        with self.assertRaises(TypeError):
            parse_rule(None)

    def test_bytes_rejected(self):
        with self.assertRaises(TypeError):
            parse_rule(b"a")


class GlobRuleDataclass(unittest.TestCase):
    def test_frozen(self):
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_default_not_negated(self):
        self.assertFalse(GlobRule("a").negated)

    def test_pattern_must_be_str(self):
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_pattern_must_not_be_empty(self):
        with self.assertRaises(PathGlobError):
            GlobRule("")

    def test_pattern_must_not_be_absolute(self):
        with self.assertRaises(PathGlobError):
            GlobRule("/a")

    def test_negated_must_be_bool(self):
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_negated_none_rejected(self):
        with self.assertRaises(TypeError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]


class MatchPathInvalidInput(unittest.TestCase):
    def test_pattern_wrong_type(self):
        with self.assertRaises(TypeError):
            match_path(1, "a")  # type: ignore[arg-type]

    def test_path_wrong_type(self):
        with self.assertRaises(TypeError):
            match_path("a", None)  # type: ignore[arg-type]

    def test_pattern_empty(self):
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_path_empty(self):
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_path_absolute(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "/etc")

    def test_pattern_absolute(self):
        with self.assertRaises(PathGlobError):
            match_path("/*", "a")

    def test_path_parent_segment(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "a/../b")

    def test_pattern_parent_segment(self):
        with self.assertRaises(PathGlobError):
            match_path("../*", "a")

    def test_path_dot_segment(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "./a")

    def test_path_empty_segment(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "a//b")

    def test_path_trailing_slash(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "a/")

    def test_path_nul(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "a\x00b")

    def test_path_too_long(self):
        with self.assertRaises(PathGlobError):
            match_path("*", "a" * (MAX_LENGTH + 1))

    def test_pattern_too_long(self):
        with self.assertRaises(PathGlobError):
            match_path("a" * (MAX_LENGTH + 1), "a")

    def test_bytes_path_rejected(self):
        with self.assertRaises(TypeError):
            match_path("*", b"a")


class PathGlobInvalidInput(unittest.TestCase):
    def test_paths_is_str_rejected(self):
        with self.assertRaises(TypeError):
            path_glob("abc", ["*"])

    def test_paths_is_bytes_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(b"abc", ["*"])

    def test_paths_not_iterable_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(5, ["*"])  # type: ignore[arg-type]

    def test_rules_is_str_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(["a"], "*")

    def test_rules_not_iterable_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(["a"], None)  # type: ignore[arg-type]

    def test_path_item_list_rejected(self):
        with self.assertRaises(TypeError):
            path_glob([["a"]], ["*"])  # type: ignore[list-item]

    def test_path_item_none_rejected(self):
        with self.assertRaises(TypeError):
            path_glob([None], ["*"])  # type: ignore[list-item]

    def test_path_item_int_rejected(self):
        with self.assertRaises(TypeError):
            path_glob([1], ["*"])  # type: ignore[list-item]

    def test_rule_item_int_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(["a"], [1])  # type: ignore[list-item]

    def test_rule_item_list_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(["a"], [["*"]])  # type: ignore[list-item]

    def test_empty_path_item_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob([""], ["*"])

    def test_empty_rule_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a"], [""])

    def test_bare_bang_rule_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["!"])

    def test_traversal_path_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["../etc/passwd"], ["**"])

    def test_traversal_in_rule_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["a/../*"])

    def test_negated_traversal_rule_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["!../*"])

    def test_absolute_path_item_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["/abs"], ["*"])

    def test_absolute_rule_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["abs"], ["!/abs"])

    def test_nul_in_rule_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["a\x00"])

    def test_bad_path_rejected_even_if_no_rule_matches(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a", "b//c"], ["zzz"])

    def test_bad_rule_rejected_even_with_no_paths(self):
        with self.assertRaises(PathGlobError):
            path_glob([], ["a/./b"])

    def test_path_too_long_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a" * (MAX_LENGTH + 1)], ["*"])

    def test_rule_too_long_rejected(self):
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["a" * (MAX_LENGTH + 1)])

    def test_glob_rule_bad_negated_in_list_rejected(self):
        with self.assertRaises(TypeError):
            path_glob(["a"], [GlobRule("a", negated="yes")])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
