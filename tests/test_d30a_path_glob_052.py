import unittest

from repo_ready.d30a_path_glob_052 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    path_glob,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "fileX.txt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))
        self.assertTrue(match_path("**/a.py", "a.py"))

    def test_double_star_trailing(self) -> None:
        self.assertTrue(match_path("docs/**", "docs/a/b.md"))
        self.assertFalse(match_path("docs/**", "other/b.md"))

    def test_double_star_inside_segment_acts_like_star(self) -> None:
        self.assertTrue(match_path("a**b", "aXb"))
        self.assertFalse(match_path("a**b", "aX/b"))

    def test_wildcards_skip_hidden_segments(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("src/*", "src/.hidden"))
        self.assertTrue(match_path(".*", ".env"))

    def test_double_star_skips_hidden_directories(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))
        self.assertFalse(match_path("**/x.py", "a/.cache/x.py"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))
        self.assertFalse(match_path("a/b", "a/b/c"))

    def test_match_path_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]

    def test_match_path_rejects_unsafe_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")
        with self.assertRaises(PathGlobError):
            match_path("/abs", "abs")
        with self.assertRaises(PathGlobError):
            match_path("a/../b", "a/b")
        with self.assertRaises(PathGlobError):
            match_path("a//b", "a/b")
        with self.assertRaises(PathGlobError):
            match_path("a/", "a")
        with self.assertRaises(PathGlobError):
            match_path("a\x00", "a")

    def test_match_path_rejects_unsafe_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a", "")
        with self.assertRaises(PathGlobError):
            match_path("**", "/etc/passwd")
        with self.assertRaises(PathGlobError):
            match_path("**", "../secret")
        with self.assertRaises(PathGlobError):
            match_path("**", "a/./b")
        with self.assertRaises(PathGlobError):
            match_path("**", "a//b")
        with self.assertRaises(PathGlobError):
            match_path("**", "a\x00b")


class TestParseRule(unittest.TestCase):
    def test_plain_rule_is_positive(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_bang_prefix_negates(self) -> None:
        self.assertEqual(parse_rule("!src/**/gen.py"), GlobRule("src/**/gen.py", True))

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_bang_keeps_literal_bang(self) -> None:
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", True))

    def test_parse_rule_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(b"a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_parse_rule_rejects_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")


class TestGlobRule(unittest.TestCase):
    def test_fields_are_validated(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern=["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="../a")

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestPathGlob(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/x.md", "src/pkg/c.py", "src/a.py", ".env"]

    def test_basic_include(self) -> None:
        self.assertEqual(path_glob(["src/**/*.py"], self.PATHS),
                         ("src/a.py", "src/b.py", "src/pkg/c.py"))

    def test_output_is_sorted_and_unique(self) -> None:
        result = path_glob(["**"], self.PATHS)
        self.assertEqual(result, tuple(sorted(set(self.PATHS) - {".env"})))

    def test_negation_excludes(self) -> None:
        self.assertEqual(path_glob(["**", "!docs/**"], self.PATHS),
                         ("src/a.py", "src/b.py", "src/pkg/c.py"))

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(path_glob(["src/**", "!src/**", "src/a.py"], self.PATHS),
                         ("src/a.py",))

    def test_negation_before_include_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["!src/a.py", "src/**"], ["src/a.py"]), ("src/a.py",))

    def test_path_matched_by_no_rule_is_dropped(self) -> None:
        self.assertEqual(path_glob(["docs/*"], ["src/a.py"]), ())

    def test_accepts_glob_rule_objects(self) -> None:
        self.assertEqual(path_glob([GlobRule("src/**"), GlobRule("src/a.py", True)],
                                   ["src/a.py", "src/b.py"]), ("src/b.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(path_glob([], ["a"]), ())
        self.assertEqual(path_glob(["**"], []), ())
        self.assertEqual(path_glob((), ()), ())

    def test_tuple_inputs_accepted(self) -> None:
        self.assertEqual(path_glob(("a*",), ("a1", "b1")), ("a1",))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["**"], ["a"]), tuple)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = path_glob(["**"], ["a/z", "a/b", "A/x"])
        backward = path_glob(["**"], ["A/x", "a/b", "a/z"])
        self.assertEqual(forward, backward)
        self.assertEqual(forward, ("A/x", "a/b", "a/z"))

    def test_rejects_str_as_rules_or_paths(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("**", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["**"], "a")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["**"], None)  # type: ignore[arg-type]

    def test_rejects_nested_list_rule(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([["a"]], ["a"])  # type: ignore[list-item]

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], [["a"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["**"], [1])  # type: ignore[list-item]

    def test_rejects_traversal_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["src/a.py", "../etc/passwd"])

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["/etc/passwd"])

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], [""])

    def test_rejects_empty_segment_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a//b"])
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a/"])

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a\x00"])

    def test_rejects_invalid_pattern_in_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["src/../x"], ["a"])
        with self.assertRaises(PathGlobError):
            path_glob(["!"], ["a"])
        with self.assertRaises(PathGlobError):
            path_glob(["/abs"], ["abs"])

    def test_invalid_path_rejected_even_without_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([], ["../x"])


if __name__ == "__main__":
    unittest.main()
