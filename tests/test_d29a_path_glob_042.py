import dataclasses
import unittest

from repo_ready.d29a_path_glob_042 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
)


class TestMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_path("*.py", "a.py"))
        self.assertFalse(match_path("*.py", ".py"))  # hidden-file rule

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("*.py", "src/a.py"))

    def test_star_matches_empty(self) -> None:
        self.assertTrue(match_path("a*b", "ab"))

    def test_question_mark_single_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))

    def test_question_mark_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("a?b", "a/b"))

    def test_bracket_set(self) -> None:
        self.assertTrue(match_path("[abc]x", "bx"))
        self.assertFalse(match_path("[abc]x", "dx"))

    def test_bracket_range(self) -> None:
        self.assertTrue(match_path("[a-c]x", "bx"))
        self.assertFalse(match_path("[a-c]x", "dx"))

    def test_bracket_negation_bang_and_caret(self) -> None:
        self.assertTrue(match_path("[!a]x", "bx"))
        self.assertFalse(match_path("[!a]x", "ax"))
        self.assertTrue(match_path("[^a]x", "bx"))
        self.assertFalse(match_path("[^a]x", "ax"))

    def test_bracket_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("[]]x", "]x"))

    def test_bracket_trailing_dash_is_literal(self) -> None:
        self.assertTrue(match_path("[a-]x", "-x"))
        self.assertTrue(match_path("[a-]x", "ax"))

    def test_bracket_literal_dash_first(self) -> None:
        self.assertTrue(match_path("[-a]x", "-x"))

    def test_backslash_escapes_metacharacter(self) -> None:
        self.assertTrue(match_path("a\\*b", "a*b"))
        self.assertFalse(match_path("a\\*b", "axb"))

    def test_backslash_escapes_bracket(self) -> None:
        self.assertTrue(match_path("a\\[b", "a[b"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+(b).txt", "a+(b).txt"))
        self.assertFalse(match_path("a+(b).txt", "aab.txt"))

    def test_segment_count_must_match_without_double_star(self) -> None:
        self.assertFalse(match_path("a/b", "a"))
        self.assertFalse(match_path("a", "a/b"))


class TestDoubleStar(unittest.TestCase):
    def test_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_one_segment(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/a.py"))

    def test_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "x/y/a.py"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("build/**", "build/a/b"))
        self.assertTrue(match_path("build/**", "build/a"))
        self.assertTrue(match_path("build/**", "build"))  # ** may match zero segments

    def test_lone_double_star_matches_any_visible_path(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_is_not_partial_segment(self) -> None:
        self.assertFalse(match_path("a**b", "a/x/b"))
        self.assertTrue(match_path("a**b", "axxb"))

    def test_double_star_skips_hidden_directories(self) -> None:
        self.assertFalse(match_path("**/a.py", ".git/a.py"))
        self.assertFalse(match_path("**", ".hidden/x"))

    def test_double_star_crosses_visible_after_hidden_component(self) -> None:
        self.assertFalse(match_path("**/x", "a/.b/x"))

    def test_deep_path_does_not_hit_recursion_limit(self) -> None:
        path = "/".join(["d"] * 3000) + "/f.py"
        self.assertTrue(match_path("**/f.py", path))


class TestHiddenFiles(unittest.TestCase):
    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))

    def test_question_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("?env", ".env"))

    def test_bracket_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("[.]env", ".env"))

    def test_explicit_leading_dot_matches(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))

    def test_dot_inside_name_is_fine(self) -> None:
        self.assertTrue(match_path("*", "a.env"))


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!build/**"), GlobRule("build/**", True))

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_rule_matches_ignores_negation(self) -> None:
        self.assertTrue(parse_rule("!a/*").matches("a/b"))

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_bang_keeps_literal_bang_pattern(self) -> None:
        rule = parse_rule("!!x")
        self.assertTrue(rule.negated)
        self.assertEqual(rule.pattern, "!x")

    def test_parse_rule_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(b"a")  # type: ignore[arg-type]


class TestGlobRuleValidation(unittest.TestCase):
    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("")

    def test_pattern_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", None)  # type: ignore[arg-type]

    def test_pattern_validated_on_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("[abc")


class TestTraversalAndMalformed(unittest.TestCase):
    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("/etc/*")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("*", "/etc/passwd")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("../secret")

    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "a/../b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a/./b", "a/b")
        with self.assertRaises(PathGlobError):
            match_path("a/b", "a/./b")

    def test_empty_segment_rejected(self) -> None:
        for bad in ("a//b", "a/", "/a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path("a/b", bad)
        with self.assertRaises(PathGlobError):
            parse_rule("a//b")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "a\x00")
        with self.assertRaises(PathGlobError):
            parse_rule("a\x00")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("[ab")

    def test_empty_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("[]")
        with self.assertRaises(PathGlobError):
            parse_rule("[!]")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("[z-a]")

    def test_dangling_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("a\\")

    def test_bad_path_type_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                match_path("a", bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path(1, "a")  # type: ignore[arg-type]

    def test_bool_is_not_a_string(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", True)  # type: ignore[arg-type]


class TestSelectPaths(unittest.TestCase):
    def test_empty_patterns_select_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a.py"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_accepts_generator_of_paths(self) -> None:
        self.assertEqual(select_paths(["*"], (p for p in ["b", "a"])), ("a", "b"))

    def test_sorted_and_deduplicated(self) -> None:
        result = select_paths(["*.py", "a*"], ["b.py", "a.py", "a.py", "A.py"])
        self.assertEqual(result, ("A.py", "a.py", "b.py"))

    def test_negation_excludes_earlier_match(self) -> None:
        result = select_paths(["**/*.py", "!tests/**"], ["src/a.py", "tests/t.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_positive_reincludes(self) -> None:
        result = select_paths(["**", "!a/**", "a/keep.py"], ["a/x", "a/keep.py", "b"])
        self.assertEqual(result, ("a/keep.py", "b"))

    def test_order_matters(self) -> None:
        self.assertEqual(select_paths(["!a", "a"], ["a"]), ("a",))
        self.assertEqual(select_paths(["a", "!a"], ["a"]), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(["!a"], ["a", "b"]), ())

    def test_glob_rule_objects_accepted(self) -> None:
        result = select_paths([GlobRule("*.py")], ["x.py", "y.txt"])
        self.assertEqual(result, ("x.py",))

    def test_result_is_deterministic(self) -> None:
        paths = ["c/1", "a/2", "b/3", "a/1"]
        first = select_paths(["**"], paths)
        self.assertEqual(first, select_paths(["**"], list(reversed(paths))))
        self.assertEqual(first, ("a/1", "a/2", "b/3", "c/1"))

    def test_patterns_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("*.py", ["a.py"])  # type: ignore[arg-type]

    def test_patterns_must_be_sequence_not_set(self) -> None:
        with self.assertRaises(TypeError):
            select_paths({"*.py"}, ["a.py"])  # type: ignore[arg-type]

    def test_paths_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["*"], "a.py")  # type: ignore[arg-type]

    def test_each_pattern_type_checked(self) -> None:
        for bad in (None, 1, b"*", ["*"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                select_paths([bad], ["a"])  # type: ignore[list-item]

    def test_each_path_type_checked(self) -> None:
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                select_paths(["*"], [bad])  # type: ignore[list-item]

    def test_malformed_pattern_in_list_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["*", "!"], ["a"])

    def test_traversal_path_raises_instead_of_dropping(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["ok", "../escape"])

    def test_absolute_path_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["/abs"])

    def test_empty_path_entry_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], [""])

    def test_no_rules_no_paths_validation_still_runs(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([], ["../x"])


if __name__ == "__main__":
    unittest.main()
