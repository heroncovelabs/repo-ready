import unittest

from repo_ready.d29a_path_glob_072 import (
    GlobError,
    GlobRule,
    glob_paths,
    match_path,
    parse_rule,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))

    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_class_and_negated_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileX.txt"))
        self.assertTrue(match_path("file[!0-9].txt", "fileX.txt"))
        self.assertFalse(match_path("file[!0-9].txt", "file1.txt"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_doublestar_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/app.py", "src/app.py"))

    def test_doublestar_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/app.py", "src/a/b/c/app.py"))
        self.assertTrue(match_path("**/app.py", "app.py"))
        self.assertTrue(match_path("**", "any/thing/here"))

    def test_doublestar_only_special_as_whole_segment(self) -> None:
        # "a**b" is an ordinary "*" segment, so it cannot cross a slash.
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "a/b"))

    def test_doublestar_in_middle_requires_suffix(self) -> None:
        self.assertFalse(match_path("src/**/app.py", "src/a/other.py"))

    def test_consecutive_doublestars(self) -> None:
        self.assertTrue(match_path("**/**/x", "x"))
        self.assertTrue(match_path("**/**/x", "p/q/x"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_long_path_does_not_hit_recursion_limit(self) -> None:
        path = "/".join(["d"] * 5000) + "/f.txt"
        self.assertTrue(match_path("**/f.txt", path))
        self.assertTrue(match_path("**", path))

    def test_leading_bang_is_literal_in_match_path(self) -> None:
        self.assertTrue(match_path("!keep", "!keep"))
        self.assertFalse(match_path("!keep", "keep"))


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule(pattern="src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule(pattern="src/gen/**", negated=True))

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_empty_rule_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")

    def test_non_string_rule_is_rejected(self) -> None:
        for bad in (None, 3, b"src/*", ["src"]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_rule_matches_method(self) -> None:
        self.assertTrue(GlobRule("a/**/*.py").matches("a/x/y.py"))
        self.assertFalse(GlobRule("a/**/*.py").matches("b/x/y.py"))


class TestGlobRuleValidation(unittest.TestCase):
    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule(pattern="")

    def test_non_string_pattern_rejected(self) -> None:
        for bad in (None, 0, False, ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                GlobRule(pattern=bad)  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        for bad in (0, 1, "yes", None):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                GlobRule(pattern="a", negated=bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestTraversalRejection(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        for bad in ("../secret", "a/../b", "a/b/..", ".."):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                match_path("**", bad)

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("../etc/*")
        with self.assertRaises(GlobError):
            GlobRule("src/../*")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "./a")
        with self.assertRaises(GlobError):
            GlobRule("a/./b")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "/etc/passwd")
        with self.assertRaises(GlobError):
            GlobRule("/abs/*")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "a\\b")
        with self.assertRaises(GlobError):
            GlobRule("a\\*")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "a\0b")
        with self.assertRaises(GlobError):
            GlobRule("a\0*")


class TestMalformedPaths(unittest.TestCase):
    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("*", "")

    def test_empty_segments_rejected(self) -> None:
        for bad in ("a//b", "a/", "/", "a//"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                match_path("**", bad)

    def test_non_string_path_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                match_path("*", bad)  # type: ignore[arg-type]

    def test_pattern_with_empty_segment_rejected(self) -> None:
        for bad in ("a//b", "a/", "/a", "/"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                GlobRule(bad)

    def test_glob_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestGlobPaths(unittest.TestCase):
    def test_empty_rules_select_nothing(self) -> None:
        self.assertEqual(glob_paths([], ["a.py"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(glob_paths(["**"], []), ())

    def test_both_empty(self) -> None:
        self.assertEqual(glob_paths([], []), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(glob_paths(["!a.py"], ["a.py", "b.py"]), ())

    def test_unmatched_paths_are_not_returned(self) -> None:
        self.assertEqual(glob_paths(["*.py"], ["a.py", "b.txt"]), ("a.py",))

    def test_result_is_sorted_and_deduplicated(self) -> None:
        paths = ["src/b.py", "src/a.py", "src/b.py", "src/c.py"]
        self.assertEqual(glob_paths(["src/*.py"], paths), ("src/a.py", "src/b.py", "src/c.py"))

    def test_sorting_is_codepoint_order(self) -> None:
        self.assertEqual(glob_paths(["*"], ["b", "B", "a"]), ("B", "a", "b"))

    def test_input_order_does_not_change_result(self) -> None:
        paths = ["x/1", "x/2", "y/1"]
        self.assertEqual(glob_paths(["**"], paths), glob_paths(["**"], list(reversed(paths))))

    def test_negation_removes_matches(self) -> None:
        result = glob_paths(["src/**/*.py", "!src/gen/**"], ["src/a.py", "src/gen/b.py", "src/c/d.py"])
        self.assertEqual(result, ("src/a.py", "src/c/d.py"))

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(glob_paths(["**", "!a.py"], ["a.py", "b.py"]), ("b.py",))
        self.assertEqual(glob_paths(["!a.py", "**"], ["a.py", "b.py"]), ("a.py", "b.py"))

    def test_negation_then_reinclusion(self) -> None:
        rules = ["**/*.md", "!docs/**", "docs/keep.md"]
        self.assertEqual(
            glob_paths(rules, ["README.md", "docs/a.md", "docs/keep.md"]),
            ("README.md", "docs/keep.md"),
        )

    def test_accepts_glob_rule_objects_mixed_with_strings(self) -> None:
        rules = [GlobRule("src/**"), "!src/skip.py"]
        self.assertEqual(glob_paths(rules, ["src/skip.py", "src/ok.py"]), ("src/ok.py",))

    def test_accepts_tuples_and_sets(self) -> None:
        self.assertEqual(glob_paths(("*.py",), {"a.py", "b.txt"}), ("a.py",))

    def test_rules_string_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths("*.py", ["a.py"])

    def test_paths_string_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths(["*.py"], "a.py")

    def test_bytes_inputs_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths([b"*.py"], ["a.py"])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            glob_paths(["*.py"], [b"a.py"])  # type: ignore[list-item]

    def test_nested_list_element_rejected_without_type_error(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths(["*"], [["a.py"]])  # type: ignore[list-item]

    def test_bad_rule_element_rejected(self) -> None:
        for bad in (None, 1, ["*"]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                glob_paths([bad], ["a"])  # type: ignore[list-item]

    def test_none_inputs_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            glob_paths(["*"], None)  # type: ignore[arg-type]

    def test_mapping_inputs_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths({"*": 1}, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            glob_paths(["*"], {"a": 1})  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths(["*"], 42)  # type: ignore[arg-type]

    def test_invalid_path_anywhere_rejects_whole_call(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths(["**"], ["ok.py", "../escape.py"])

    def test_invalid_rule_anywhere_rejects_whole_call(self) -> None:
        with self.assertRaises(GlobError):
            glob_paths(["**", "!"], ["ok.py"])

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(glob_paths(["**"], ["a"]), tuple)


if __name__ == "__main__":
    unittest.main()
