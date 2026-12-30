import dataclasses
import unittest

from repo_ready.d30b_path_glob_202 import (
    GlobError,
    GlobRule,
    match_path,
    select_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))
        self.assertFalse(match_path("src", "src/a.py"))

    def test_star_and_question_stay_within_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/.py.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_path("?.txt", "a.txt"))
        self.assertFalse(match_path("?.txt", "ab.txt"))
        self.assertTrue(match_path("*", "anything"))

    def test_bracket_expressions(self) -> None:
        self.assertTrue(match_path("[abc].txt", "b.txt"))
        self.assertFalse(match_path("[abc].txt", "d.txt"))
        self.assertTrue(match_path("file[0-9]", "file7"))
        self.assertFalse(match_path("file[0-9]", "filex"))
        self.assertTrue(match_path("[!a]x", "bx"))
        self.assertFalse(match_path("[!a]x", "ax"))
        self.assertTrue(match_path("[]a]", "]"))
        self.assertTrue(match_path("[!]]", "a"))
        self.assertFalse(match_path("[!]]", "]"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[\\]]", "]"))
        self.assertTrue(match_path("[^]", "^"))

    def test_character_classes(self) -> None:
        self.assertTrue(match_path("v[[:digit:]]", "v7"))
        self.assertFalse(match_path("v[[:digit:]]", "vx"))
        self.assertTrue(match_path("[[:upper:]_]*", "_init"))
        self.assertTrue(match_path("[![:alnum:]]", "-"))
        self.assertFalse(match_path("[![:alnum:]]", "a"))
        self.assertTrue(match_path("x[[:punct:]]", "x]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(c).{1}$", "a+b(c).{1}$"))
        self.assertFalse(match_path("a.c", "abc"))

    def test_backslash_escapes(self) -> None:
        self.assertTrue(match_path("\\*.txt", "*.txt"))
        self.assertFalse(match_path("\\*.txt", "a.txt"))
        self.assertTrue(match_path("\\!x", "!x"))
        self.assertTrue(match_path("a\\?", "a?"))

    def test_double_star(self) -> None:
        self.assertTrue(match_path("**/a.py", "a.py"))
        self.assertTrue(match_path("**/a.py", "x/y/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))
        self.assertTrue(match_path("src/**/a.py", "src/x/y/a.py"))
        self.assertFalse(match_path("src/**/a.py", "lib/a.py"))
        self.assertTrue(match_path("src/**", "src"))
        self.assertTrue(match_path("src/**", "src/x/y"))
        self.assertTrue(match_path("**", "a/b/c"))
        self.assertTrue(match_path("a/**/**/b", "a/x/b"))
        self.assertTrue(match_path("a/**/b/**/c", "a/1/b/2/3/c"))
        self.assertFalse(match_path("a/**/b/**/c", "a/1/2/3/c"))

    def test_leading_dot_must_be_explicit(self) -> None:
        self.assertFalse(match_path("*", ".hidden"))
        self.assertFalse(match_path("?hidden", ".hidden"))
        self.assertFalse(match_path("[.]hidden", ".hidden"))
        self.assertTrue(match_path(".*", ".hidden"))
        self.assertTrue(match_path("\\.hidden", ".hidden"))
        self.assertFalse(match_path("**/a.py", ".git/a.py"))
        self.assertFalse(match_path("**", ".git/config"))
        self.assertTrue(match_path(".git/**", ".git/config"))
        self.assertTrue(match_path("*.cfg", "a.b.cfg"))

    def test_long_paths_do_not_blow_up(self) -> None:
        path = "/".join(["d"] * 60) + "/x"
        self.assertFalse(match_path("**/a/**/b/**/c/**/e", path))
        self.assertTrue(match_path("**/d/**/x", path))


class TestInvalidPatterns(unittest.TestCase):
    def assert_bad(self, pattern: object, fragment: str) -> None:
        with self.assertRaises(GlobError) as ctx:
            match_path(pattern, "a")  # type: ignore[arg-type]
        self.assertIn(fragment, str(ctx.exception))

    def test_type_and_empty(self) -> None:
        self.assert_bad(None, "must be a string")
        self.assert_bad(b"a", "must be a string")
        self.assert_bad("", "must not be empty")

    def test_structure(self) -> None:
        self.assert_bad("/abs", "relative")
        self.assert_bad("a//b", "empty segments")
        self.assert_bad("a/", "empty segments")
        self.assert_bad("a\nb", "control characters")
        self.assert_bad("a\x00", "control characters")
        self.assert_bad("a\n", "control characters")

    def test_traversal(self) -> None:
        for pattern in ("..", "../a", "a/../b", "a/..", ".", "./a", "\\.\\.", "a/\\."):
            with self.subTest(pattern=pattern):
                self.assert_bad(pattern, "traversal")

    def test_misplaced_double_star(self) -> None:
        for pattern in ("a**", "**b", "***", "a/**x/b", "x**y"):
            with self.subTest(pattern=pattern):
                self.assert_bad(pattern, "whole path segment")

    def test_brackets(self) -> None:
        self.assert_bad("[abc", "unterminated")
        self.assert_bad("[", "unterminated")
        self.assert_bad("[!", "unterminated")
        self.assert_bad("[]", "unterminated")
        self.assert_bad("[a/b]", "unterminated")
        self.assert_bad("[z-a]", "reversed range")
        self.assert_bad("[a\\", "trailing backslash")
        self.assert_bad("[a-\\", "trailing backslash")
        self.assert_bad("[[:bogus:]]", "unknown character class")
        self.assert_bad("[[:alpha]", "unknown character class")

    def test_trailing_backslash(self) -> None:
        self.assert_bad("a\\", "trailing backslash")
        self.assert_bad("a\\/b", "trailing backslash")

    def test_leading_negation_needs_escape(self) -> None:
        self.assert_bad("!a", "must not start with '!'")


class TestValidatePath(unittest.TestCase):
    def test_returns_segments(self) -> None:
        self.assertEqual(validate_path("a/b/c.txt"), ("a", "b", "c.txt"))
        self.assertEqual(validate_path(".hidden"), (".hidden",))
        self.assertEqual(validate_path("...")[0], "...")

    def test_rejects_malformed(self) -> None:
        cases = {
            None: "must be a string",
            3: "must be a string",
            "": "must not be empty",
            "/etc/passwd": "relative",
            "a//b": "empty segments",
            "a/": "empty segments",
            "..": "traversal",
            "a/../b": "traversal",
            "./a": "traversal",
            "a/.": "traversal",
            "..\\a": "backslashes",
            "a\n": "control characters",
            "a\tb": "control characters",
            "a\x7f": "control characters",
            "a\x85": "control characters",
        }
        for path, fragment in cases.items():
            with self.subTest(path=path):
                with self.assertRaises(GlobError) as ctx:
                    validate_path(path)
                self.assertIn(fragment, str(ctx.exception))

    def test_match_path_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "../secret")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestGlobRule(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py"))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(GlobRule.parse("\\!x"), GlobRule("\\!x"))

    def test_parse_rejects_malformed(self) -> None:
        for text in ("", "!", "!!x", "!/abs", "!../x", 5):
            with self.subTest(text=text):
                with self.assertRaises(GlobError):
                    GlobRule.parse(text)  # type: ignore[arg-type]

    def test_constructor_validation(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a**")
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("!a")

    def test_matches_ignores_negation(self) -> None:
        rule = GlobRule("src/**/*.py", negated=True)
        self.assertTrue(rule.matches("src/x/a.py"))
        self.assertFalse(rule.matches("src/x/a.txt"))

    def test_frozen_and_repr(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]
        self.assertEqual(repr(rule), "GlobRule(pattern='a', negated=False)")


class TestSelectPaths(unittest.TestCase):
    PATHS = (
        "src/b.py",
        "src/a.py",
        "src/pkg/c.py",
        "src/pkg/test_c.py",
        "docs/index.md",
        "a-b",
        "a/b",
        ".github/ci.yml",
    )

    def test_basic_selection_is_sorted(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py"], self.PATHS),
            ("src/a.py", "src/b.py", "src/pkg/c.py", "src/pkg/test_c.py"),
        )

    def test_negation_and_last_rule_wins(self) -> None:
        rules = ["src/**", "!**/test_*.py", "!src/pkg/**", "src/pkg/c.py"]
        self.assertEqual(
            select_paths(rules, self.PATHS),
            ("src/a.py", "src/b.py", "src/pkg/c.py"),
        )

    def test_rule_objects_and_strings_mix(self) -> None:
        rules = [GlobRule("**"), GlobRule("docs/**", negated=True), "!*"]
        self.assertEqual(
            select_paths(rules, self.PATHS),
            ("a/b", "src/a.py", "src/b.py", "src/pkg/c.py", "src/pkg/test_c.py"),
        )

    def test_segment_wise_ordering(self) -> None:
        self.assertEqual(select_paths(["a*", "a/*"], ["a-b", "a/b"]), ("a/b", "a-b"))

    def test_deterministic_and_deduplicated(self) -> None:
        paths = ["z", "y", "x", "y", "z"]
        first = select_paths(["*"], paths)
        self.assertEqual(first, ("x", "y", "z"))
        self.assertEqual(first, select_paths(["*"], reversed(paths)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_hidden_paths_need_explicit_rule(self) -> None:
        self.assertNotIn(".github/ci.yml", select_paths(["**"], self.PATHS))
        self.assertEqual(select_paths([".*/**"], self.PATHS), (".github/ci.yml",))

    def test_accepts_generator_of_paths(self) -> None:
        self.assertEqual(select_paths(("*",), (p for p in ["b", "a"])), ("a", "b"))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(GlobError):
            select_paths("**", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            select_paths({"**"}, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            select_paths(["**"], "a")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            select_paths([3], ["a"])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            select_paths(["a/../b"], ["a"])

    def test_malformed_path_records_rejected(self) -> None:
        for bad in ("../x", "/abs", "a//b", "", None, "a\n"):
            with self.subTest(path=bad):
                with self.assertRaises(GlobError):
                    select_paths(["**"], ["ok", bad])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
