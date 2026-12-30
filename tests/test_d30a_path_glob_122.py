import unittest

from repo_ready.d30a_path_glob_122 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    match_path,
    parse_rule,
    select_paths,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*.py", "src/.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_single_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileX.txt"))
        self.assertTrue(match_path("file[!0-9].txt", "fileX.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_one_segment(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/pkg/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "deep/er/a.py"))
        self.assertFalse(match_path("**/a.py", "deep/er/b.py"))

    def test_trailing_double_star(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertFalse(match_path("src/**", "other/a"))

    def test_double_star_only(self) -> None:
        self.assertTrue(match_path("**", "any/thing/here"))

    def test_double_star_inside_segment_acts_like_star(self) -> None:
        self.assertTrue(match_path("src/a**.py", "src/abc.py"))
        self.assertFalse(match_path("src/a**.py", "src/x/abc.py"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(match_path("**/**/a", "a"))
        self.assertTrue(match_path("**/**/a", "x/y/a"))

    def test_single_char_path_and_pattern(self) -> None:
        self.assertTrue(match_path("a", "a"))
        self.assertFalse(match_path("a", "b"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_path_longer_than_pattern(self) -> None:
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]

    def test_rejects_empty_pattern(self) -> None:
        with self.assertRaises(GlobError):
            match_path("", "a")

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a", "")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a", "/etc/passwd")

    def test_rejects_absolute_pattern(self) -> None:
        with self.assertRaises(GlobError):
            match_path("/a", "a")

    def test_rejects_parent_traversal_in_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "src/../secret")

    def test_rejects_parent_traversal_in_pattern(self) -> None:
        with self.assertRaises(GlobError):
            match_path("../**", "a")

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaises(GlobError):
            match_path("./a", "a")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a//b", "a/b")

    def test_rejects_trailing_separator(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a/", "a")

    def test_rejects_nul_character(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a", "a\x00")

    def test_rejects_over_length_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "a" * (MAX_LENGTH + 1))

    def test_accepts_max_length_path(self) -> None:
        self.assertTrue(match_path("**", "a" * MAX_LENGTH))


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/**/gen.py"), GlobRule("src/**/gen.py", True))

    def test_bare_bang_is_empty_pattern(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_empty_rule(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")

    def test_rule_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_negated_absolute_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!/etc")


class TestGlobRule(unittest.TestCase):
    def test_defaults_to_positive(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(3)  # type: ignore[arg-type]

    def test_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_rejects_traversal_pattern(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a/../b")

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/x.md", "src/pkg/c.py", "README.md"]

    def test_positive_rule_selects_matches_sorted(self) -> None:
        self.assertEqual(
            select_paths(["src/**"], self.PATHS),
            ("src/a.py", "src/b.py", "src/pkg/c.py"),
        )

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_no_match_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["nothing/**"], self.PATHS), ())

    def test_negation_after_positive_excludes(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "!src/pkg/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_positive_after_negation_reincludes(self) -> None:
        self.assertEqual(
            select_paths(["**", "!src/**", "src/a.py"], self.PATHS),
            ("README.md", "docs/x.md", "src/a.py"),
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(
            select_paths(["!src/a.py", "src/**"], self.PATHS),
            ("src/a.py", "src/b.py", "src/pkg/c.py"),
        )

    def test_negation_without_positive_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!src/**"], self.PATHS), ())

    def test_accepts_glob_rule_objects(self) -> None:
        self.assertEqual(
            select_paths([GlobRule("src/**"), GlobRule("src/a.py", True)], self.PATHS),
            ("src/b.py", "src/pkg/c.py"),
        )

    def test_duplicate_paths_are_deduplicated(self) -> None:
        self.assertEqual(select_paths(["a"], ["a", "a", "a"]), ("a",))

    def test_output_is_independent_of_input_order(self) -> None:
        forward = select_paths(["**"], self.PATHS)
        backward = select_paths(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward, tuple(sorted(self.PATHS)))

    def test_uppercase_sorts_before_lowercase(self) -> None:
        self.assertEqual(select_paths(["*"], ["b", "B", "a"]), ("B", "a", "b"))

    def test_accepts_generators(self) -> None:
        self.assertEqual(
            select_paths((r for r in ["**"]), (p for p in ["z", "y"])),
            ("y", "z"),
        )

    def test_rejects_string_as_rules(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("**", ["a"])

    def test_rejects_string_as_paths(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], "abc")

    def test_rejects_none_rules(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]

    def test_rejects_none_paths(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], None)  # type: ignore[arg-type]

    def test_rejects_non_iterable_rules(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(3, ["a"])  # type: ignore[arg-type]

    def test_rejects_non_str_rule_element(self) -> None:
        with self.assertRaises(TypeError):
            select_paths([["a"]], ["a"])  # type: ignore[list-item]

    def test_rejects_list_rule_element_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], [["a"]])  # type: ignore[list-item]

    def test_rejects_non_str_path_element(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], [1])  # type: ignore[list-item]

    def test_rejects_bytes_path_element(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], [b"a"])  # type: ignore[list-item]

    def test_rejects_empty_rule_string(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([""], ["a"])

    def test_rejects_empty_path_string(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["**"], [""])

    def test_rejects_traversal_path(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["**"], ["a/../../etc/passwd"])

    def test_rejects_absolute_path_even_when_unmatched(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["nothing"], ["/abs"])

    def test_rejects_traversal_rule_even_when_no_paths(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["../x"], [])

    def test_rejects_bad_rule_element_even_when_no_paths(self) -> None:
        with self.assertRaises(TypeError):
            select_paths([1], [])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
