import dataclasses
import unittest

from repo_ready.d29a_path_glob_052 import (
    GlobRule,
    PathGlobError,
    glob_match,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestGlobMatch(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(glob_match("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/a.py"))

    def test_star_matches_empty_name(self) -> None:
        self.assertTrue(glob_match("src/*", "src/x"))
        self.assertTrue(glob_match("a*b", "ab"))

    def test_question_matches_exactly_one_character(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "a/c"))

    def test_character_class(self) -> None:
        self.assertTrue(glob_match("file[0-9].txt", "file7.txt"))
        self.assertFalse(glob_match("file[0-9].txt", "fileX.txt"))

    def test_negated_character_class(self) -> None:
        self.assertTrue(glob_match("file[!0-9].txt", "fileX.txt"))
        self.assertFalse(glob_match("file[!0-9].txt", "file1.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/z/a.py"))
        self.assertTrue(glob_match("src/**", "src/x/y"))

    def test_double_star_does_not_match_outside_prefix(self) -> None:
        self.assertFalse(glob_match("src/**/a.py", "lib/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(glob_match("**/*.md", "README.md"))
        self.assertTrue(glob_match("**/*.md", "docs/a/b.md"))
        self.assertFalse(glob_match("**/*.md", "docs/a/b.txt"))

    def test_star_does_not_cross_slash_even_with_double_star_around(self) -> None:
        self.assertFalse(glob_match("*", "a/b"))
        self.assertTrue(glob_match("**", "a/b"))

    def test_hidden_segments_need_literal_dot(self) -> None:
        self.assertFalse(glob_match("*", ".env"))
        self.assertFalse(glob_match("[.]*", "x"))
        self.assertTrue(glob_match(".*", ".env"))
        self.assertTrue(glob_match(".env", ".env"))

    def test_double_star_skips_hidden_directories(self) -> None:
        self.assertFalse(glob_match("**/x.py", ".git/x.py"))
        self.assertTrue(glob_match("**/x.py", "a/x.py"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(glob_match("A.py", "a.py"))

    def test_invalid_pattern_and_path_raise(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("", "a")
        with self.assertRaises(PathGlobError):
            glob_match("a", "")

    def test_non_string_arguments_raise(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            glob_match("a", ["a"])  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")
        with self.assertRaises(PathGlobError):
            validate_pattern("/src/*")

    def test_traversal_rejected(self) -> None:
        for bad in ("../x", "a/../x", "a/..", ".."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                glob_match(bad, "a")

    def test_dot_and_empty_segments_rejected(self) -> None:
        for bad in ("./a", "a/./b", "a//b", "a/", "a/."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_drive_prefix_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("C:/x")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")

    def test_double_star_must_be_whole_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a**b")
        with self.assertRaises(PathGlobError):
            validate_pattern("src/**.py")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[b")

    def test_valid_values_pass(self) -> None:
        validate_path("src/pkg/a.py")
        validate_pattern("src/**/*.py")


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_bare_bang_is_empty_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_non_string_rule_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            parse_rule(b"a")  # type: ignore[arg-type]

    def test_rule_with_invalid_pattern_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!../x")


class TestGlobRule(unittest.TestCase):
    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]

    def test_rejects_invalid_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("")


class TestSelectPaths(unittest.TestCase):
    def test_empty_rules_keep_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a.py"]), ())

    def test_empty_paths_give_empty_result(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_positive_rules_select_matches(self) -> None:
        self.assertEqual(
            select_paths(["src/**/*.py"], ["src/a.py", "docs/b.md", "src/x/c.py"]),
            ("src/a.py", "src/x/c.py"),
        )

    def test_negation_removes_earlier_matches(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "src/c.py"]
        self.assertEqual(select_paths(["src/**", "!src/gen/**"], paths), ("src/a.py", "src/c.py"))

    def test_last_matching_rule_wins(self) -> None:
        paths = ["src/a.py"]
        self.assertEqual(select_paths(["!src/*.py", "src/*.py"], paths), ("src/a.py",))
        self.assertEqual(select_paths(["src/*.py", "!src/*.py"], paths), ())

    def test_negation_without_prior_match_keeps_nothing(self) -> None:
        self.assertEqual(select_paths(["!src/*.py"], ["src/a.py"]), ())

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("**/*.py"), GlobRule("tests/**", negated=True)]
        self.assertEqual(
            select_paths(rules, ["a.py", "tests/t.py"]), ("a.py",)
        )

    def test_mixed_rule_kinds(self) -> None:
        rules = ["**", GlobRule("b", negated=True)]
        self.assertEqual(select_paths(rules, ["a", "b"]), ("a",))

    def test_output_sorted_and_unique(self) -> None:
        paths = ["b.py", "a.py", "b.py", "B.py", "a/z.py"]
        result = select_paths(["**/*.py"], paths)
        self.assertEqual(result, ("B.py", "a.py", "a/z.py", "b.py"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        paths = ["c", "a", "b"]
        self.assertEqual(select_paths(["*"], paths), select_paths(["*"], reversed(paths)))

    def test_accepts_tuple_and_generator(self) -> None:
        self.assertEqual(select_paths(("*",), ("a", "b")), ("a", "b"))
        self.assertEqual(select_paths(["*"], (p for p in ["x"])), ("x",))

    def test_rejects_non_sequence_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths("*", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            select_paths(None, ["a"])  # type: ignore[arg-type]

    def test_rejects_bad_rule_items(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([1], ["a"])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            select_paths([["*"]], ["a"])  # type: ignore[list-item]

    def test_rejects_non_iterable_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["*"], 5)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            select_paths(["*"], "abc")

    def test_rejects_bad_path_items(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["*"], ["a", None])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            select_paths(["*"], [["a"]])  # type: ignore[list-item]

    def test_rejects_traversal_in_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["ok", "../escape"])

    def test_rejects_traversal_in_rules_even_when_no_path_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["../*"], ["a"])

    def test_bad_path_in_a_later_position_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["*"], ["a", "b", ""])


if __name__ == "__main__":
    unittest.main()
