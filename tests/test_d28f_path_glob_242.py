import dataclasses
import itertools
import unittest

from repo_ready.d28f_path_glob_242 import (
    GlobError,
    GlobRule,
    glob_match,
    parse_rule,
    select_paths,
)


class TestGlobMatch(unittest.TestCase):
    def test_single_segment_wildcards(self) -> None:
        self.assertTrue(glob_match("*.py", "a.py"))
        self.assertFalse(glob_match("*.py", "src/a.py"))
        self.assertTrue(glob_match("src/?.txt", "src/a.txt"))
        self.assertFalse(glob_match("src/?.txt", "src/ab.txt"))

    def test_character_classes(self) -> None:
        self.assertTrue(glob_match("[ab].py", "a.py"))
        self.assertFalse(glob_match("[ab].py", "c.py"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(glob_match("src/**", "src"))
        self.assertTrue(glob_match("src/**/*.py", "src/a.py"))
        self.assertTrue(glob_match("src/**/*.py", "src/a/b/c.py"))
        self.assertFalse(glob_match("src/**/*.py", "tests/a.py"))
        self.assertTrue(glob_match("**/x", "x"))
        self.assertTrue(glob_match("**/x", "a/b/x"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(glob_match("src/*", "src/a/b"))
        self.assertTrue(glob_match("src/*", "src/a"))

    def test_pattern_and_path_are_normalized(self) -> None:
        self.assertTrue(glob_match("./src//*.py", "src//a.py"))
        self.assertTrue(glob_match("src/*.py", "./src/a.py"))

    def test_invalid_pattern_raises(self) -> None:
        for bad in ("", "   ", "/abs/*", "../x", "a**b", "!src/*", "C:/x", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                glob_match(bad, "a")

    def test_invalid_path_raises(self) -> None:
        for bad in ("", "  ", "/abs", "../up", "src/../x", "C:/x"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                glob_match("*", bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(GlobError):
            glob_match(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            glob_match("*", 3)  # type: ignore[arg-type]


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        rule = parse_rule("src/**/*.py")
        self.assertEqual(rule, GlobRule("src/**/*.py", False))
        self.assertEqual(rule.segments, ("src", "**", "*.py"))

    def test_negated_rule(self) -> None:
        rule = parse_rule("!src/gen/**")
        self.assertEqual(rule, GlobRule("src/gen/**", True))

    def test_normalizes_pattern(self) -> None:
        self.assertEqual(GlobRule("./src//a/").pattern, "src/a")

    def test_invalid_rules_raise(self) -> None:
        for bad in ("", "!", "  !  ", "!/abs", "../x"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                parse_rule(bad)
        with self.assertRaises(GlobError):
            parse_rule(5)  # type: ignore[arg-type]

    def test_glob_rule_validation(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("!a")
        with self.assertRaises(GlobError):
            GlobRule("a**")

    def test_glob_rule_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("a").pattern = "b"  # type: ignore[misc]


class TestSelectPaths(unittest.TestCase):
    def test_negation_excludes_later_matches(self) -> None:
        rules = ["src/**/*.py", "!src/gen/**"]
        paths = ["src/b.py", "src/gen/x.py", "src/a/c.py", "docs/x.md"]
        self.assertEqual(select_paths(rules, paths), ("src/a/c.py", "src/b.py"))

    def test_last_matching_rule_wins(self) -> None:
        rules = ["!src/**", "src/a.py"]
        paths = ["src/a.py", "src/b.py"]
        self.assertEqual(select_paths(rules, paths), ("src/a.py",))

    def test_negation_first_has_no_effect_on_later_include(self) -> None:
        rules = ["*.md", "!README.md"]
        paths = ["README.md", "CHANGELOG.md", "x.py"]
        self.assertEqual(select_paths(rules, paths), ("CHANGELOG.md",))

    def test_output_sorted_and_unique(self) -> None:
        self.assertEqual(select_paths(["*"], ["b", "a", "b", "./a"]), ("a", "b"))

    def test_accepts_parsed_rules(self) -> None:
        rules = [GlobRule("*.py"), parse_rule("!skip.py")]
        self.assertEqual(
            select_paths(rules, ["skip.py", "keep.py", "x.md"]), ("keep.py",)
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["a"]), ())
        self.assertEqual(select_paths(["*"], []), ())
        self.assertEqual(select_paths([], []), ())

    def test_no_match_is_excluded(self) -> None:
        self.assertEqual(select_paths(["docs/*.md"], ["src/a.py"]), ())

    def test_result_independent_of_path_order(self) -> None:
        rules = ["**/*.py", "!tests/**"]
        paths = ["src/a.py", "tests/t.py", "b.py", "src/c/d.py"]
        expected = select_paths(rules, paths)
        self.assertEqual(expected, ("b.py", "src/a.py", "src/c/d.py"))
        for perm in itertools.permutations(paths):
            self.assertEqual(select_paths(rules, perm), expected)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(GlobError):
            select_paths("*.py", ["a.py"])
        with self.assertRaises(GlobError):
            select_paths(["*.py"], "a.py")
        with self.assertRaises(GlobError):
            select_paths([3], ["a.py"])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["*.py"], [""])
        with self.assertRaises(GlobError):
            select_paths(["*.py"], ["../a.py"])
        with self.assertRaises(GlobError):
            select_paths(["!"], ["a"])
        with self.assertRaises(GlobError):
            select_paths(None, ["a"])  # type: ignore[arg-type]


class TestAwkwardInputs(unittest.TestCase):
    def test_lone_recursive_pattern_matches_any_depth(self) -> None:
        self.assertTrue(glob_match("**", "a"))
        self.assertTrue(glob_match("**", "a/b/c.txt"))
        self.assertEqual(select_paths(["**"], ["z/y", "a"]), ("a", "z/y"))

    def test_negation_only_rule_set_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], ["a.py", "src/b.py"]), ())

    def test_negation_last_removes_everything_it_covers(self) -> None:
        rules = ["src/**", "!src/**"]
        self.assertEqual(select_paths(rules, ["src/a.py", "src"]), ())

    def test_one_bad_path_among_valid_paths_raises(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["*.py"], ["a.py", "", "b.py"])

    def test_one_bad_rule_among_valid_rules_raises(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["*.py", "!", "x.py"], ["a.py"])

    def test_first_and_last_items_are_handled(self) -> None:
        paths = ["first.py", "middle.py", "last.py"]
        self.assertEqual(select_paths(["*.py"], paths), ("first.py", "last.py", "middle.py"))
        self.assertEqual(select_paths(["last.py"], paths), ("last.py",))
        self.assertEqual(select_paths(["first.py"], paths), ("first.py",))

    def test_call_after_rejected_call_is_unaffected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["*.py"], ["/abs.py"])
        self.assertEqual(select_paths(["*.py"], ["ok.py"]), ("ok.py",))

    def test_empty_segment_in_pattern_is_collapsed(self) -> None:
        self.assertTrue(glob_match("src//a.py", "src/a.py"))
        self.assertFalse(glob_match("src/a.py", "src/b.py"))


if __name__ == "__main__":
    unittest.main()
