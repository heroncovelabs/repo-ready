import dataclasses
import unittest

from repo_ready.d29a_path_glob_112 import (
    GlobRule,
    PathGlobError,
    filter_paths,
    glob_match,
    normalize_relpath,
    parse_rule,
)


class TestNormalizeRelpath(unittest.TestCase):
    def test_drops_dot_segments(self) -> None:
        self.assertEqual(normalize_relpath("./src/a.py"), "src/a.py")
        self.assertEqual(normalize_relpath("src/./a.py"), "src/a.py")
        self.assertEqual(normalize_relpath("src/./b"), "src/b")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "   ", "/etc/x", "../x", "src/../x", "src//a", "src/a/", "a\\b", "a\x00b", " a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_relpath(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, b"a/b", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_relpath(bad)  # type: ignore[arg-type]

    def test_rejects_dot_only_paths(self) -> None:
        for bad in (".", "./.", "./"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_relpath(bad)


class TestGlobMatch(unittest.TestCase):
    def test_star_and_question_stay_inside_one_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/a.py"))
        self.assertTrue(glob_match("src/?.py", "src/a.py"))
        self.assertFalse(glob_match("src/?.py", "src/ab.py"))

    def test_character_classes(self) -> None:
        self.assertTrue(glob_match("f[ab].txt", "fa.txt"))
        self.assertFalse(glob_match("f[ab].txt", "fc.txt"))
        self.assertTrue(glob_match("f[!ab].txt", "fc.txt"))
        self.assertFalse(glob_match("f[!ab].txt", "fa.txt"))

    def test_recursive_segment_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/a.py"))
        self.assertFalse(glob_match("src/**/a.py", "lib/a.py"))
        self.assertTrue(glob_match("**/x", "x"))
        self.assertTrue(glob_match("**", "a/b/c"))
        self.assertTrue(glob_match("a/**", "a/b"))
        self.assertTrue(glob_match("a/**", "a/b/c"))

    def test_recursive_is_only_special_as_whole_segment(self) -> None:
        self.assertFalse(glob_match("a**b", "a/x/b"))
        self.assertTrue(glob_match("a**b", "axxb"))

    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("README.md", "README.md"))
        self.assertFalse(glob_match("README.md", "readme.md"))

    def test_leading_dot_needs_explicit_dot(self) -> None:
        self.assertFalse(glob_match("*", ".env"))
        self.assertFalse(glob_match("**/*.py", ".hidden/a.py"))
        self.assertFalse(glob_match("**/a.py", ".hidden/a.py"))
        self.assertFalse(glob_match("?env", ".env"))
        self.assertTrue(glob_match(".*", ".env"))
        self.assertTrue(glob_match("**/.env", "x/.env"))

    def test_dot_pattern_prefix_is_ignored_in_pattern(self) -> None:
        self.assertTrue(glob_match("./src/*.py", "src/a.py"))

    def test_rejects_negated_pattern_in_glob_match(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("!src/*.py", "src/a.py")

    def test_rejects_invalid_pattern_and_path(self) -> None:
        for bad_pattern in ("", "/abs/*", "../x", "src//x", "a\\b", None, 3):
            with self.subTest(pattern=bad_pattern), self.assertRaises(PathGlobError):
                glob_match(bad_pattern, "a")  # type: ignore[arg-type]
        for bad_path in ("", "../x", "/x", None):
            with self.subTest(path=bad_path), self.assertRaises(PathGlobError):
                glob_match("*", bad_path)  # type: ignore[arg-type]

    def test_dot_only_pattern_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match(".", "a")


class TestParseRule(unittest.TestCase):
    def test_plain_and_negated_rules(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", False))
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_rejects_malformed_rules(self) -> None:
        for bad in ("", "!", "!!a", "!/abs", "!../x", "a//b", 5, None):
            with self.subTest(rule=bad), self.assertRaises(PathGlobError):
                parse_rule(bad)  # type: ignore[arg-type]


class TestGlobRule(unittest.TestCase):
    def test_is_frozen_and_canonical(self) -> None:
        rule = GlobRule("./src/a")
        self.assertEqual(rule.pattern, "src/a")
        self.assertFalse(rule.negated)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]

    def test_matches_delegates_to_glob(self) -> None:
        self.assertTrue(GlobRule("src/**").matches("src/a/b.py"))
        self.assertFalse(GlobRule("src/*").matches("src/a/b.py"))

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(None)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("!a")
        with self.assertRaises(PathGlobError):
            GlobRule("../a")


class TestFilterPaths(unittest.TestCase):
    def test_include_and_negation_last_match_wins(self) -> None:
        paths = ["src/b.py", "src/gen/x.py", "src/a.py", "docs/x.md"]
        self.assertEqual(
            filter_paths(["src/**/*.py", "!src/gen/**"], paths),
            ("src/a.py", "src/b.py"),
        )

    def test_reinclusion_after_negation(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py", "!src/**", "src/keep.py"], ["src/a.py", "src/keep.py", "t/a.py"]),
            ("src/keep.py", "t/a.py"),
        )

    def test_negation_only_keeps_nothing(self) -> None:
        self.assertEqual(filter_paths(["!**"], ["a", "b/c"]), ())

    def test_output_is_sorted_and_deduplicated(self) -> None:
        result = filter_paths(["**"], ["b", "a/z", "./a/z", "a", "a/a"])
        self.assertEqual(result, ("a", "a/a", "a/z", "b"))

    def test_deterministic_across_input_order(self) -> None:
        paths = ["z/1", "a/2", "m/3"]
        self.assertEqual(
            filter_paths(["**"], paths),
            filter_paths(["**"], list(reversed(paths))),
        )

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("src/gen/**", negated=True)]
        self.assertEqual(filter_paths(rules, ["src/a", "src/gen/b"]), ("src/a",))

    def test_empty_inputs_give_empty_tuple(self) -> None:
        self.assertEqual(filter_paths([], ["a"]), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths([], []), ())

    def test_no_match_drops_path(self) -> None:
        self.assertEqual(filter_paths(["src/*.py"], ["docs/a.md"]), ())

    def test_rejects_single_string_arguments(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths("src/**", ["src/a"])
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], "src/a")

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths([None], ["a"])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["a", None])  # type: ignore[list-item]
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["a", "../escape"])
        with self.assertRaises(PathGlobError):
            filter_paths(["**"], ["/abs"])
        with self.assertRaises(PathGlobError):
            filter_paths(["!"], ["a"])


if __name__ == "__main__":
    unittest.main()
