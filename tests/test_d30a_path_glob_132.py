import unittest

from repo_ready.d30a_path_glob_132 import (
    GlobRule,
    PathGlobError,
    match_path,
    normalize_path,
    parse_rule,
    select_paths,
)


class TestMatchPathHappy(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/app.py", "src/other.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertTrue(match_path("src/*.py", "src/.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("file[12].txt", "file2.txt"))
        self.assertFalse(match_path("file[12].txt", "file3.txt"))
        self.assertTrue(match_path("file[!12].txt", "file3.txt"))
        self.assertFalse(match_path("file[!12].txt", "file1.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("a/**/b.py", "a/b.py"))

    def test_double_star_matches_one_segment(self) -> None:
        self.assertTrue(match_path("a/**/b.py", "a/x/b.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("a/**/b.py", "a/x/y/z/b.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/conftest.py", "conftest.py"))
        self.assertTrue(match_path("**/conftest.py", "tests/unit/conftest.py"))
        self.assertFalse(match_path("**/conftest.py", "tests/unit/test_x.py"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_path("docs/**", "docs/a.md"))
        self.assertTrue(match_path("docs/**", "docs/a/b/c.md"))
        self.assertTrue(match_path("docs/**", "docs"))
        self.assertFalse(match_path("docs/**", "src/a.md"))

    def test_lone_double_star_matches_any_path(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_with_segment_wildcards(self) -> None:
        self.assertTrue(match_path("**/test_*.py", "tests/a/test_x.py"))
        self.assertFalse(match_path("**/test_*.py", "tests/a/x_test.py"))


class TestMatchPathInvalid(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            match_path(["a"], "a")  # type: ignore[arg-type]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]

    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path("a", None)  # type: ignore[arg-type]

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_negated_text_is_not_a_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("!a", "a")

    def test_pattern_with_traversal_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("../a", "a")

    def test_pattern_with_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a//b", "a/b")

    def test_path_with_traversal_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("*", "a/../b")


class TestNormalizePath(unittest.TestCase):
    def test_returns_valid_path_unchanged(self) -> None:
        self.assertEqual(normalize_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_dotfile_is_allowed(self) -> None:
        self.assertEqual(normalize_path(".github/x.yml"), ".github/x.yml")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("/etc/passwd")

    def test_rejects_traversal(self) -> None:
        for bad in ("..", "../x", "a/../b", "a/.."):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)

    def test_rejects_dot_segment(self) -> None:
        for bad in (".", "./a", "a/./b"):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)

    def test_rejects_empty_segments(self) -> None:
        for bad in ("a//b", "a/", "a//"):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a\\b")

    def test_rejects_nul(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a\x00b")


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule(pattern="src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/**"), GlobRule(pattern="src/**", negated=True))

    def test_bare_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!a")

    def test_empty_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_rule_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]


class TestGlobRuleDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern=1)  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]

    def test_invalid_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="a/../b")

    def test_leading_bang_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="!a")


class TestSelectPathsHappy(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a.py"]), [])

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), [])

    def test_positive_rule_selects_matches(self) -> None:
        self.assertEqual(select_paths(["*.py"], ["a.py", "b.md"]), ["a.py"])

    def test_output_is_sorted(self) -> None:
        self.assertEqual(
            select_paths(["**"], ["b/z.py", "a.py", "b/a.py"]),
            ["a.py", "b/a.py", "b/z.py"],
        )

    def test_output_is_unique(self) -> None:
        self.assertEqual(select_paths(["*", "a*"], ["a", "a", "b"]), ["a", "b"])

    def test_negation_removes_matches(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"]),
            ["src/a.py"],
        )

    def test_later_positive_rule_reincludes(self) -> None:
        self.assertEqual(
            select_paths(["**", "!*.log", "keep.log"], ["a.log", "keep.log", "b.py"]),
            ["b.py", "keep.log"],
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(select_paths(["!*.py", "*.py"], ["a.py"]), ["a.py"])

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!*.py"], ["a.py", "b.md"]), [])

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("**/*.py"), GlobRule("tests/**", negated=True)]
        self.assertEqual(
            select_paths(rules, ["a/b.py", "tests/t.py"]),
            ["a/b.py"],
        )

    def test_mixed_str_and_rule_objects(self) -> None:
        self.assertEqual(
            select_paths(["**", GlobRule("*.md", negated=True)], ["a.md", "b.py"]),
            ["b.py"],
        )

    def test_order_of_input_paths_does_not_matter(self) -> None:
        a = select_paths(["**"], ["x", "y", "z"])
        b = select_paths(["**"], ["z", "x", "y"])
        self.assertEqual(a, b)

    def test_tuple_rules_and_generator_paths(self) -> None:
        paths = (p for p in ["a.py", "b.py"])
        self.assertEqual(select_paths(("*.py",), paths), ["a.py", "b.py"])

    def test_set_of_paths_accepted(self) -> None:
        self.assertEqual(select_paths(["*"], {"b", "a"}), ["a", "b"])


class TestSelectPathsInvalid(unittest.TestCase):
    def test_rules_as_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("*.py", ["a.py"])  # type: ignore[arg-type]

    def test_paths_as_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["*"], "a.py")  # type: ignore[arg-type]

    def test_rules_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]

    def test_paths_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["*"], None)  # type: ignore[arg-type]

    def test_rule_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths([1], ["a"])  # type: ignore[list-item]

    def test_rule_list_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths([["*"]], ["a"])  # type: ignore[list-item]

    def test_invalid_rule_text_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["../*"], ["a"])

    def test_empty_rule_text_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([""], ["a"])

    def test_path_element_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["*"], ["a", 3])  # type: ignore[list-item]

    def test_path_element_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["*"], [None])  # type: ignore[list-item]

    def test_malformed_path_rejected_even_without_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([], ["../escape"])

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["/etc/passwd"])

    def test_traversal_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["a", "b/../../c"])

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], [""])

    def test_backslash_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["a\\b"])


if __name__ == "__main__":
    unittest.main()
