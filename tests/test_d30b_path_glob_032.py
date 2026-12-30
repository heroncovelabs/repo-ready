import unittest

from repo_ready.d30b_path_glob_032 import (
    GlobError,
    GlobRule,
    match_path,
    parse_rule,
    path_glob,
    validate_path,
)

PATHS = ["README.md", "src/a.py", "src/b.txt", "src/pkg/c.py", "src/pkg/deep/d.py", "tests/test_a.py", ".env", "src/.hidden.py"]


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/*.py"), GlobRule("src/*.py", True))

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(Exception):
            rule.pattern = "b"  # type: ignore[misc]

    def test_bang_alone_is_empty_pattern(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_empty_rule_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")

    def test_double_negation_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!!a")

    def test_non_str_rejected(self) -> None:
        for bad in (None, 1, b"a.py", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("/etc/*")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("src/")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("src//a.py")

    def test_traversal_in_pattern_rejected(self) -> None:
        for bad in ("../a", "src/../a", "./a", "a/."):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_backslash_and_nul_rejected(self) -> None:
        for bad in ("src\\a", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_partial_recursive_segment_rejected(self) -> None:
        for bad in ("a**", "**b", "a/x**y/b"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)

    def test_whole_recursive_segment_accepted(self) -> None:
        self.assertEqual(parse_rule("**/*.py").pattern, "**/*.py")


class TestValidatePath(unittest.TestCase):
    def test_valid_path_returned(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")

    def test_invalid_paths_rejected(self) -> None:
        for bad in ("", "/abs", "a/", "a//b", "../x", "a/../b", ".", "a\\b", "a\x00", "a/./b"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                validate_path(bad)

    def test_wrong_type_rejected(self) -> None:
        for bad in (None, 0, False, ["a"], ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                validate_path(bad)


class TestMatchPath(unittest.TestCase):
    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/c.py"))

    def test_question_mark_single_char(self) -> None:
        self.assertTrue(match_path("src/?.py", "src/a.py"))
        self.assertFalse(match_path("src/?.py", "src/ab.py"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("src/[ab].txt", "src/b.txt"))
        self.assertFalse(match_path("src/[ab].txt", "src/c.txt"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/c.py", "src/c.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/d.py", "src/pkg/deep/d.py"))
        self.assertTrue(match_path("**/*.py", "src/pkg/deep/d.py"))

    def test_recursive_alone_matches_everything_visible(self) -> None:
        self.assertTrue(match_path("**", "a/b/c"))

    def test_literal_match(self) -> None:
        self.assertTrue(match_path("README.md", "README.md"))
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_wildcard_does_not_match_hidden(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("src/*.py", "src/.hidden.py"))
        self.assertFalse(match_path("**/*.py", "src/.hidden.py"))

    def test_explicit_dot_matches_hidden(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path("src/.*.py", "src/.hidden.py"))

    def test_recursive_does_not_descend_into_hidden_dirs(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))

    def test_pattern_longer_than_path(self) -> None:
        self.assertFalse(match_path("src/pkg/deep/d.py/x", "src/pkg/deep/d.py"))

    def test_negated_pattern_rejected_by_match_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("!src/*", "src/a.py")

    def test_invalid_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("src/*", "../src/a.py")


class TestPathGlob(unittest.TestCase):
    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], PATHS), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []), ())

    def test_single_include(self) -> None:
        self.assertEqual(path_glob(["src/*.py"], PATHS), ("src/a.py",))

    def test_multiple_includes_union(self) -> None:
        self.assertEqual(
            path_glob(["src/*.py", "tests/*.py"], PATHS),
            ("src/a.py", "tests/test_a.py"),
        )

    def test_negation_removes_earlier_match(self) -> None:
        self.assertEqual(
            path_glob(["src/**", "!src/pkg/**"], PATHS),
            ("src/a.py", "src/b.txt"),
        )

    def test_later_include_overrides_negation(self) -> None:
        self.assertEqual(
            path_glob(["**/*.py", "!src/**", "src/a.py"], PATHS),
            ("src/a.py", "tests/test_a.py"),
        )

    def test_negation_before_include_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["!src/a.py", "src/a.py"], PATHS), ("src/a.py",))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!**"], PATHS), ())

    def test_output_sorted_regardless_of_input_order(self) -> None:
        forward = path_glob(["**"], PATHS)
        backward = path_glob(["**"], list(reversed(PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward), sorted(forward))

    def test_duplicate_paths_deduplicated(self) -> None:
        self.assertEqual(path_glob(["src/a.py"], ["src/a.py", "src/a.py"]), ("src/a.py",))

    def test_duplicate_rules_are_harmless(self) -> None:
        self.assertEqual(path_glob(["src/a.py", "src/a.py"], PATHS), ("src/a.py",))

    def test_tuples_accepted(self) -> None:
        self.assertEqual(path_glob(("src/a.py",), tuple(PATHS)), ("src/a.py",))

    def test_hidden_files_excluded_by_default(self) -> None:
        self.assertNotIn(".env", path_glob(["**"], PATHS))
        self.assertIn(".env", path_glob([".*"], PATHS))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["**"], PATHS), tuple)

    def test_rules_not_list_rejected(self) -> None:
        for bad in ("src/*", None, 1, {"a"}):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                path_glob(bad, PATHS)

    def test_paths_not_list_rejected(self) -> None:
        for bad in ("src/a.py", None, 1, {"a"}):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                path_glob(["**"], bad)

    def test_malformed_rule_in_list_rejected(self) -> None:
        for bad in (["src/*", None], ["src/*", ""], ["src/*", ["a"]], ["../x"]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                path_glob(bad, PATHS)

    def test_malformed_path_in_list_rejected(self) -> None:
        for bad in (["a.py", None], ["a.py", ["a"]], ["a.py", "../a"], ["a.py", "/a"], ["a.py", ""]):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                path_glob(["**"], bad)

    def test_unhashable_path_item_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], [["a"]])

    def test_non_list_items_do_not_crash_with_type_error(self) -> None:
        with self.assertRaises(GlobError):
            path_glob([1], PATHS)


if __name__ == "__main__":
    unittest.main()
