import unittest

from repo_ready.d30b_path_glob_092 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_match_is_whole_path_only(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src"))

    def test_star_and_question_stay_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_path("src/?.py", "src/a.py"))
        self.assertFalse(match_path("src/?.py", "src/ab.py"))

    def test_bracket_expressions(self) -> None:
        self.assertTrue(match_path("f[ab].txt", "fa.txt"))
        self.assertFalse(match_path("f[ab].txt", "fc.txt"))
        self.assertTrue(match_path("f[!ab].txt", "fc.txt"))

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/x/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_path("src/**/a.py", "other/a.py"))
        self.assertFalse(match_path("src/**/a.py", "src/x/b.py"))

    def test_leading_and_trailing_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "x/y/a.py"))
        self.assertTrue(match_path("src/**", "src"))
        self.assertTrue(match_path("src/**", "src/x/y"))
        self.assertFalse(match_path("src/**", "lib/x"))

    def test_lone_double_star_matches_everything(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(match_path("a/**/**/b", "a/b"))
        self.assertTrue(match_path("a/**/**/b", "a/x/y/b"))
        self.assertFalse(match_path("a/**/**/b", "a/x/y/c"))

    def test_double_star_needs_backtracking(self) -> None:
        self.assertTrue(match_path("**/*.py/**/x", "a/b.py/c/d/x"))
        self.assertFalse(match_path("**/*.py/**/x", "a/b.txt/x/y"))

    def test_dotfiles_are_matched_like_other_names(self) -> None:
        self.assertTrue(match_path("**/.env", ".env"))
        self.assertTrue(match_path("*", ".hidden"))

    def test_glob_characters_in_path_are_literal_names(self) -> None:
        self.assertTrue(match_path("a/*", "a/*"))
        self.assertFalse(match_path("a/x", "a/*"))
        self.assertFalse(match_path("a/[x]", "a/[x]"))
        self.assertTrue(match_path("a/[x]", "a/x"))

    def test_rejects_non_string_pattern_and_path(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path(bad, "a")  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path("a", bad)  # type: ignore[arg-type]

    def test_rejects_empty_pattern_and_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("", "a")
        with self.assertRaises(PathGlobError):
            match_path("a", "")

    def test_rejects_traversal_and_absolute_paths(self) -> None:
        for bad in ("/etc/passwd", "../x", "src/../x", "./src", "src/.", "a//b", "a/", "/"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path(bad, "a")
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path("a", bad)

    def test_rejects_backslash_and_nul(self) -> None:
        for bad in ("a\\b", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path(bad, "a")
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path("a", bad)

    def test_rejects_partial_double_star_segment(self) -> None:
        for bad in ("a**", "**b", "a/x**y/b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                match_path(bad, "a")

    def test_trailing_newline_is_not_ignored(self) -> None:
        self.assertFalse(match_path("a.py", "a.py\n"))
        with self.assertRaises(PathGlobError):
            match_path("a.py\n/", "a.py")


class TestParseRule(unittest.TestCase):
    def test_plain_and_negated_rules(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", negated=True))

    def test_empty_negation_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, GlobRule("a")):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                parse_rule(bad)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_default_is_positive(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(None)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("../a")
        with self.assertRaises(PathGlobError):
            GlobRule("")

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/gen/x.py", "docs/readme.md", "src/a.py"]

    def test_positive_rules_union_and_sort(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**/*.py"]),
            ("src/a.py", "src/b.py", "src/gen/x.py"),
        )

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(select_paths(["a", "a", "a"], ["a"]), ("a",))

    def test_negation_removes_matches_in_order(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!src/gen/**"]),
            ("src/a.py", "src/b.py"),
        )

    def test_negation_before_positive_is_overridden(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["!src/gen/**", "src/**"]),
            ("src/a.py", "src/b.py", "src/gen/x.py"),
        )

    def test_accepts_glob_rule_objects_and_strings_mixed(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, [GlobRule("src/**"), "!src/gen/**"]),
            ("src/a.py", "src/b.py"),
        )

    def test_empty_inputs_yield_empty_tuple(self) -> None:
        self.assertEqual(select_paths([], ["a"]), ())
        self.assertEqual(select_paths(["a"], []), ())
        self.assertEqual(select_paths([], []), ())
        self.assertEqual(select_paths(iter([]), iter([])), ())

    def test_no_rule_matches_yields_empty(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["nothing/**"]), ())

    def test_only_negated_rules_select_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!src/**"]), ())

    def test_accepts_any_iterable_and_is_deterministic(self) -> None:
        forward = select_paths(iter(self.PATHS), (r for r in ["**"]))
        backward = select_paths(reversed(self.PATHS), ["**"])
        self.assertEqual(forward, backward)
        self.assertEqual(forward, tuple(sorted(set(self.PATHS))))

    def test_sort_is_by_code_point(self) -> None:
        self.assertEqual(select_paths(["b", "B", "a/z", "a"], ["**"]), ("B", "a", "a/z", "b"))

    def test_rejects_str_as_paths_or_rules_collection(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths("src/a.py", ["**"])
        with self.assertRaises(PathGlobError):
            select_paths(["a"], "**")
        with self.assertRaises(PathGlobError):
            select_paths(b"a", ["**"])

    def test_rejects_non_iterable_collections(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(None, ["**"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            select_paths(["a"], 5)  # type: ignore[arg-type]

    def test_rejects_malformed_path_record_even_if_no_rule_matches(self) -> None:
        for bad in (None, 1, b"a", "", "../x", "/abs", "a//b", "a\\b", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(["ok.py", bad], ["nothing"])  # type: ignore[list-item]

    def test_rejects_malformed_rule_record(self) -> None:
        for bad in (None, 1, ("a",), "", "!", "../x", "a**"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(["a"], [bad])  # type: ignore[list-item]

    def test_rejects_rule_record_that_is_neither_str_nor_glob_rule(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["a"], [["a"]])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
