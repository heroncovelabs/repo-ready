import dataclasses
import itertools
import unittest

from repo_ready.d28f_path_glob_062 import (
    GlobRule,
    PathGlobError,
    PathTraversalError,
    compile_pattern,
    match_path,
    normalize_path,
    select_paths,
    sort_paths,
)


class TestNormalizePath(unittest.TestCase):
    def test_drops_empty_and_dot_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("docs/"), "docs")
        self.assertEqual(normalize_path(" spaced name "), " spaced name ")

    def test_rejects_traversal(self) -> None:
        for bad in ("/etc/passwd", "../x", "a/../b", "a/.."):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                normalize_path(bad)

    def test_rejects_malformed(self) -> None:
        for bad in ("", ".", "./", "//", "a\\b", "a\0b", None, 3, b"a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_traversal_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../x")


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py", "./src//a.py"], ["src/a.pyc", "a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/.py", "src/.hidden.py"], ["src/x/a.py"])
        self.assert_matches("*", ["a", ".env"], ["a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("?.txt", ["a.txt"], ["ab.txt", ".txt", "a/b.txt"])

    def test_character_classes(self) -> None:
        self.assert_matches("[ab].c", ["a.c", "b.c"], ["c.c"])
        self.assert_matches("[!ab].c", ["c.c"], ["a.c"])
        self.assert_matches("[^ab].c", ["c.c"], ["b.c"])
        self.assert_matches("[a-c]x", ["bx"], ["dx"])
        self.assert_matches("[]a]", ["]", "a"], ["b"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])

    def test_class_never_matches_slash(self) -> None:
        self.assert_matches("a[--0]b", ["a-b", "a0b"], ["a/b"])
        self.assert_matches("a[!x]b", ["ayb"], ["a/b"])

    def test_recursive_segments(self) -> None:
        self.assert_matches("**", ["a", "a/b/c"], [])
        self.assert_matches("src/**", ["src", "src/a", "src/a/b"], ["lib/src", "srcx"])
        self.assert_matches("**/test_*.py", ["test_a.py", "t/test_a.py", "x/y/test_b.py"], ["a.py"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb", "b"])
        self.assert_matches("a/**/**/b", ["a/b", "a/x/y/b"], ["a"])

    def test_double_star_inside_segment_is_plain_star(self) -> None:
        self.assert_matches("a**b", ["ab", "axxb"], ["a/b"])

    def test_escapes(self) -> None:
        self.assert_matches("\\*.txt", ["*.txt"], ["a.txt"])
        self.assert_matches("a\\?", ["a?"], ["ab"])
        self.assert_matches("[\\]]", ["]"], ["a"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a.b+(c)", ["a.b+(c)"], ["axb+(c)", "a.bb(c)"])

    def test_invalid_patterns(self) -> None:
        for bad in ("", ".", "a[b", "[", "a\\", "[z-a]", "a\0", "a/[b/c]", None, 5):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                compile_pattern(bad)  # type: ignore[arg-type]

    def test_traversal_patterns(self) -> None:
        for bad in ("/src/*", "../*", "src/../*"):
            with self.subTest(bad=bad), self.assertRaises(PathTraversalError):
                compile_pattern(bad)

    def test_invalid_path_is_rejected(self) -> None:
        with self.assertRaises(PathTraversalError):
            match_path("**", "../secret")


class TestGlobRule(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py"))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(GlobRule.parse("\\!a"), GlobRule("\\!a"))
        self.assertTrue(GlobRule.parse("\\!a").matches("!a"))

    def test_invalid_rules(self) -> None:
        for bad in ("!", "!../x", None):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                GlobRule.parse(bad)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("*", negated="yes")  # type: ignore[arg-type]

    def test_frozen_and_repr(self) -> None:
        rule = GlobRule("*.py")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]
        self.assertEqual(repr(rule), "GlobRule(pattern='*.py', negated=False)")


class TestSortPaths(unittest.TestCase):
    def test_sorted_by_segment_and_deduplicated(self) -> None:
        paths = ["a-b", "a/b", "./a/b", "B", "a", "a/a/z"]
        self.assertEqual(sort_paths(paths), ("B", "a", "a/a/z", "a/b", "a-b"))

    def test_order_independent(self) -> None:
        paths = ["z/1", "a/2", "a/1", "m"]
        expected = sort_paths(paths)
        for perm in itertools.permutations(paths):
            self.assertEqual(sort_paths(perm), expected)

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_malformed_inputs(self) -> None:
        for bad in ("a/b", b"a", 3, ["a", None], ["../x"]):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                sort_paths(bad)  # type: ignore[arg-type]


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/__init__.py",
        "src/pkg/core.py",
        "src/pkg/vendored/lib.py",
        "tests/test_core.py",
        "README.md",
    ]

    def test_include_only(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py"]),
            (
                "src/pkg/__init__.py",
                "src/pkg/core.py",
                "src/pkg/vendored/lib.py",
                "tests/test_core.py",
            ),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!src/pkg/vendored/**", "!**/__init__.py"]),
            ("src/pkg/core.py",),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**", "!src/**", "src/pkg/vendored/*"]
        self.assertEqual(
            select_paths(self.PATHS, rules),
            ("README.md", "src/pkg/vendored/lib.py", "tests/test_core.py"),
        )

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!*.md"]), ())

    def test_accepts_rule_objects(self) -> None:
        rules = [GlobRule("**"), GlobRule("**/*.py", negated=True)]
        self.assertEqual(select_paths(self.PATHS, rules), ("README.md",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(self.PATHS, []), ())

    def test_deterministic_and_deduplicated(self) -> None:
        paths = ["b.py", "a.py", "./a.py", "c/d.py"]
        first = select_paths(paths, ["*.py"])
        self.assertEqual(first, ("a.py", "b.py"))
        self.assertEqual(select_paths(reversed(paths), ["*.py"]), first)

    def test_malformed_inputs(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(self.PATHS, "**")
        with self.assertRaises(PathGlobError):
            select_paths(self.PATHS, None)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            select_paths(self.PATHS, ["a[", "**"])
        with self.assertRaises(PathGlobError):
            select_paths(self.PATHS, [3])  # type: ignore[list-item]
        with self.assertRaises(PathTraversalError):
            select_paths(["ok", "/etc/passwd"], ["**"])


if __name__ == "__main__":
    unittest.main()
