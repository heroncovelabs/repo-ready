import dataclasses
import unittest

from repo_ready.d30b_path_glob_112 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    path_glob,
)


class TestMatchPathBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_stays_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_class_and_negated_class(self) -> None:
        self.assertTrue(match_path("file[12].txt", "file2.txt"))
        self.assertFalse(match_path("file[12].txt", "file3.txt"))
        self.assertTrue(match_path("file[!12].txt", "file3.txt"))
        self.assertFalse(match_path("file[!12].txt", "file1.txt"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_path("src/**/a.py", "lib/x/a.py"))

    def test_leading_recursive(self) -> None:
        self.assertTrue(match_path("**/*.md", "README.md"))
        self.assertTrue(match_path("**/*.md", "docs/guide/intro.md"))
        self.assertFalse(match_path("**/*.md", "docs/guide/intro.rst"))

    def test_trailing_recursive_matches_everything_below(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertFalse(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "src/.cache/a"))

    def test_only_recursive_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))
        self.assertTrue(match_path("**", "a"))

    def test_embedded_double_star_acts_as_single_star(self) -> None:
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "a/xb"))

    def test_consecutive_recursive_segments(self) -> None:
        self.assertTrue(match_path("a/**/**/b", "a/b"))
        self.assertTrue(match_path("a/**/**/b", "a/x/y/b"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_wildcards_do_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("*.py", ".hidden.py"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))

    def test_explicit_leading_dot_matches_dotfiles(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))
        self.assertTrue(match_path(".github/**/*.yml", ".github/workflows/ci.yml"))

    def test_recursive_does_not_descend_into_dot_directories(self) -> None:
        self.assertFalse(match_path("src/**/a.py", "src/.cache/a.py"))
        self.assertFalse(match_path("**/a.py", ".git/a.py"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_deep_path_does_not_hit_recursion_limit(self) -> None:
        deep = "/".join(["d"] * 5000) + "/leaf.txt"
        self.assertTrue(match_path("**/leaf.txt", deep))
        self.assertTrue(match_path("**", deep))


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_double_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!odd")

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_rule_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(b"src/*")  # type: ignore[arg-type]


class TestGlobRuleDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_default_not_negated(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_negated_must_be_bool_not_int(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", None)  # type: ignore[arg-type]

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_pattern_must_not_carry_bang(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("!a")


class TestPathGlobSelection(unittest.TestCase):
    def test_empty_rules_select_nothing(self) -> None:
        self.assertEqual(path_glob([], ["a.py"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []), ())

    def test_tuple_inputs_are_accepted(self) -> None:
        self.assertEqual(path_glob(("*.py",), ("a.py", "b.md")), ("a.py",))

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(path_glob(["!*.py"], ["a.py"]), ())

    def test_negation_removes_matches(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "src/c.md"]
        self.assertEqual(path_glob(["src/**", "!src/gen/**"], paths), ("src/a.py", "src/c.md"))

    def test_last_matching_rule_wins(self) -> None:
        paths = ["a.py"]
        self.assertEqual(path_glob(["*.py", "!a.py", "a.py"], paths), ("a.py",))
        self.assertEqual(path_glob(["*.py", "!a.py"], paths), ())

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["!a.py", "*.py"], ["a.py"]), ("a.py",))

    def test_glob_rule_objects_are_accepted(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("src/gen/**", negated=True)]
        self.assertEqual(path_glob(rules, ["src/gen/x.py", "src/y.py"]), ("src/y.py",))

    def test_mixed_str_and_rule_objects(self) -> None:
        rules = ["src/**", GlobRule("src/gen/**", True)]
        self.assertEqual(path_glob(rules, ["src/gen/x.py", "src/y.py"]), ("src/y.py",))

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(path_glob(["*.py", "a*"], ["a.py", "a.py"]), ("a.py",))

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        first = path_glob(["**"], ["b/z.py", "a.py", "b/a.py"])
        second = path_glob(["**"], ["b/a.py", "b/z.py", "a.py"])
        self.assertEqual(first, ("a.py", "b/a.py", "b/z.py"))
        self.assertEqual(first, second)

    def test_sorting_is_codepoint_order(self) -> None:
        self.assertEqual(path_glob(["*"], ["b", "B", "a"]), ("B", "a", "b"))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["*"], ["a"]), tuple)

    def test_paths_checked_even_if_not_selected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*.py"], ["a.py", "../escape.py"])

    def test_rules_are_not_mutated(self) -> None:
        rules = ["a", "!b"]
        path_glob(rules, ["a"])
        self.assertEqual(rules, ["a", "!b"])


class TestTraversalAndMalformedInput(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "../etc/passwd")
        with self.assertRaises(PathGlobError):
            match_path("**", "src/../../x")

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../*", "a")
        with self.assertRaises(PathGlobError):
            parse_rule("src/../*")
        with self.assertRaises(PathGlobError):
            path_glob(["src/../*"], ["src/a"])

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("./a", "a")
        with self.assertRaises(PathGlobError):
            match_path("a", "a/./b")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "/etc/passwd")
        with self.assertRaises(PathGlobError):
            match_path("/etc/*", "etc/x")

    def test_empty_path_and_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_empty_segments_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a//b", "a/b")
        with self.assertRaises(PathGlobError):
            match_path("a/b/", "a/b")
        with self.assertRaises(PathGlobError):
            match_path("a/b", "a//b")

    def test_nul_character_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a\x00b", "a")
        with self.assertRaises(PathGlobError):
            match_path("a", "a\x00")

    def test_trailing_newline_is_not_ignored(self) -> None:
        self.assertFalse(match_path("a.py", "a.py\n"))
        self.assertEqual(path_glob(["a.py"], ["a.py", "a.py\n"]), ("a.py",))

    def test_non_string_pattern_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path(["a"], "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path(1, "a")  # type: ignore[arg-type]

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path("a", 3.5)  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class Sub(str):
            pass

        with self.assertRaises(TypeError):
            match_path("a", Sub("a"))  # type: ignore[arg-type]

    def test_rules_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("*.py", ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(None, ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob({"*.py"}, ["a.py"])  # type: ignore[arg-type]

    def test_paths_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], "a.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["*"], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["*"], {"a.py"})  # type: ignore[arg-type]

    def test_rule_items_must_be_str_or_glob_rule(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([None], ["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob([["a"]], ["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob([("a", True)], ["a"])  # type: ignore[list-item]

    def test_path_items_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*"], ["a", None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["*"], [["a"]])  # type: ignore[list-item]

    def test_malformed_rule_in_list_raises_glob_error(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["!"], ["a"])
        with self.assertRaises(PathGlobError):
            path_glob(["a//b"], ["a/b"])

    def test_bad_rule_raises_even_with_no_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["../x"], [])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
