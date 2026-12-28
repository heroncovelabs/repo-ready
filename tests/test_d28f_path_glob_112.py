import unittest

from repo_ready.d28f_path_glob_112 import (
    GlobRule,
    PathGlobError,
    compile_pattern,
    match_path,
    normalize_path,
    parse_rule,
    select_paths,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/app.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/app.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "abbc"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileX.txt"))
        with self.assertRaises(PathGlobError):
            match_path("[a/]x", "a/x")  # a class cannot span the '/' separator

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/app.py", "src/app.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/app.py", "src/a/b/c/app.py"))
        self.assertTrue(match_path("**/*.md", "docs/guide/index.md"))

    def test_trailing_double_star_matches_directory_and_below(self) -> None:
        self.assertTrue(match_path("build/**", "build"))
        self.assertTrue(match_path("build/**", "build/out/x.o"))
        self.assertFalse(match_path("build/**", "other/x.o"))

    def test_lone_double_star_matches_any_visible_path(self) -> None:
        self.assertTrue(match_path("**", "a/b/c.txt"))
        self.assertTrue(match_path("**", "top.txt"))

    def test_double_star_does_not_cross_into_hidden_directories(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))
        self.assertFalse(match_path("**", "a/.cache/b"))

    def test_wildcards_do_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("*.env", ".env"))
        self.assertFalse(match_path("?env", ".env"))

    def test_explicit_leading_dot_matches_hidden(self) -> None:
        self.assertTrue(match_path(".env", ".env"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))
        self.assertFalse(match_path("*.PY", "app.py"))

    def test_segment_count_must_agree(self) -> None:
        self.assertFalse(match_path("a/b", "a"))
        self.assertFalse(match_path("a", "a/b"))


class TestCompilePattern(unittest.TestCase):
    def test_returns_segments(self) -> None:
        self.assertEqual(compile_pattern("src/**/*.py"), ("src", "**", "*.py"))

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"a", ["a"], True):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                compile_pattern(bad)

    def test_rejects_empty_and_nul(self) -> None:
        for bad in ("", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                compile_pattern(bad)

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_pattern("/etc/*")

    def test_rejects_empty_segments(self) -> None:
        for bad in ("a//b", "a/", "a/b/"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                compile_pattern(bad)

    def test_rejects_traversal_segments(self) -> None:
        for bad in ("../x", "a/../b", "./a", "a/."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                compile_pattern(bad)

    def test_rejects_double_star_inside_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_pattern("a**b")

    def test_rejects_unclosed_bracket(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_pattern("file[0-9")


class TestNormalizePath(unittest.TestCase):
    def test_returns_valid_path_unchanged(self) -> None:
        self.assertEqual(normalize_path("src/a.py"), "src/a.py")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 3, ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)

    def test_rejects_empty_absolute_and_nul(self) -> None:
        for bad in ("", "/etc/passwd", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)

    def test_rejects_parent_traversal(self) -> None:
        for bad in ("..", "../secret", "src/../../secret"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)

    def test_rejects_empty_and_dot_segments(self) -> None:
        for bad in ("a//b", "./a", "a/./b", "a/"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", negated=True))

    def test_bare_bang_is_invalid(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_non_str_is_invalid(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule(None)

    def test_glob_rule_validates_fields(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("../a")
        with self.assertRaises(PathGlobError):
            GlobRule(5)  # type: ignore[arg-type]


class TestSelectPaths(unittest.TestCase):
    def test_empty_rules_select_nothing(self) -> None:
        self.assertEqual(select_paths([], ["a.py"]), ())

    def test_empty_paths_select_nothing(self) -> None:
        self.assertEqual(select_paths(["**"], []), ())

    def test_unmatched_paths_are_dropped(self) -> None:
        self.assertEqual(select_paths(["*.py"], ["a.py", "b.txt"]), ("a.py",))

    def test_output_is_sorted_and_deduplicated(self) -> None:
        result = select_paths(["**"], ["z.py", "a.py", "z.py", "m/b.py"])
        self.assertEqual(result, ("a.py", "m/b.py", "z.py"))

    def test_order_of_input_does_not_change_result(self) -> None:
        first = select_paths(["**/*.py"], ["b/x.py", "a.py"])
        second = select_paths(["**/*.py"], ["a.py", "b/x.py"])
        self.assertEqual(first, second)

    def test_negation_removes_matches(self) -> None:
        result = select_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_positive_reselects(self) -> None:
        result = select_paths(["**", "!*.log", "keep.log"], ["a.log", "keep.log", "b.py"])
        self.assertEqual(result, ("b.py", "keep.log"))

    def test_negation_before_positive_has_no_effect(self) -> None:
        result = select_paths(["!*.py", "*.py"], ["a.py"])
        self.assertEqual(result, ("a.py",))

    def test_accepts_glob_rule_objects(self) -> None:
        result = select_paths([GlobRule("**"), GlobRule("x/**", negated=True)], ["x/a", "y"])
        self.assertEqual(result, ("y",))

    def test_rules_must_be_list_or_tuple(self) -> None:
        for bad in ("*.py", None, 3, {"*.py"}):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(bad, ["a.py"])  # type: ignore[arg-type]

    def test_rule_items_must_be_str_or_glob_rule(self) -> None:
        for bad in (["*.py", None], [["*.py"]], [1]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(bad, ["a.py"])  # type: ignore[arg-type]

    def test_invalid_rule_pattern_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["../x"], ["a"])

    def test_paths_must_be_collection(self) -> None:
        for bad in ("a.py", None, 7, iter(["a.py"])):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(["*"], bad)  # type: ignore[arg-type]

    def test_path_items_must_be_valid(self) -> None:
        for bad in (["a", None], [["a"]], ["a", "../b"], ["/abs"], ["a", ""]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(["**"], bad)  # type: ignore[arg-type]

    def test_path_set_is_accepted(self) -> None:
        self.assertEqual(select_paths(["**"], {"b", "a"}), ("a", "b"))

    def test_traversal_cannot_slip_past_negation(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**", "!x"], ["a/../x"])


if __name__ == "__main__":
    unittest.main()
