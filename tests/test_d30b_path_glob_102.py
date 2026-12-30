import dataclasses
import unittest

from repo_ready.d30b_path_glob_102 import (
    GlobError,
    GlobRule,
    glob_match,
    parse_rules,
    select_paths,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))
        self.assertFalse(glob_match("src/a.py", "src/b.py"))
        self.assertFalse(glob_match("src", "src/a.py"))

    def test_star_stays_in_segment(self) -> None:
        self.assertTrue(glob_match("*.py", "a.py"))
        self.assertTrue(glob_match("*.py", ".py"))
        self.assertFalse(glob_match("*.py", "src/a.py"))
        self.assertTrue(glob_match("src/*", "src/a.py"))
        self.assertFalse(glob_match("src/*", "src"))

    def test_question_mark(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "abbc"))

    def test_character_classes(self) -> None:
        self.assertTrue(glob_match("[abc].txt", "b.txt"))
        self.assertFalse(glob_match("[abc].txt", "d.txt"))
        self.assertTrue(glob_match("[a-c]x", "cx"))
        self.assertTrue(glob_match("[!a-c]x", "dx"))
        self.assertFalse(glob_match("[^a-c]x", "bx"))
        self.assertTrue(glob_match("[]]", "]"))
        self.assertTrue(glob_match("[!]]", "a"))
        self.assertTrue(glob_match("[a-]", "-"))
        self.assertTrue(glob_match("[.]x", ".x"))
        self.assertFalse(glob_match("[.]x", "ax"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(glob_match("a.txt", "abtxt"))
        self.assertTrue(glob_match("[$^]", "$"))

    def test_escapes(self) -> None:
        self.assertTrue(glob_match(r"a\*", "a*"))
        self.assertFalse(glob_match(r"a\*", "ab"))
        self.assertTrue(glob_match(r"[\]]", "]"))
        self.assertTrue(glob_match(r"\!x", "!x"))

    def test_double_star(self) -> None:
        for path in ("a.py", "src/a.py", "src/pkg/deep/a.py"):
            self.assertTrue(glob_match("**/*.py", path), path)
        self.assertTrue(glob_match("src/**", "src/a"))
        self.assertTrue(glob_match("src/**", "src/x/y"))
        self.assertFalse(glob_match("src/**", "lib/x"))
        self.assertTrue(glob_match("a/**/b", "a/b"))
        self.assertTrue(glob_match("a/**/b", "a/x/y/b"))
        self.assertFalse(glob_match("a/**/b", "a/x/c"))
        self.assertTrue(glob_match("**/**/b", "b"))
        self.assertTrue(glob_match("**", "any/depth/at/all"))

    def test_long_path_is_not_recursive(self) -> None:
        path = "/".join(["d"] * 5000) + "/f.py"
        self.assertTrue(glob_match("**/f.py", path))
        self.assertFalse(glob_match("**/g.py", path))


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("!*.log"), GlobRule("*.log", negated=True))
        self.assertEqual(GlobRule.parse("*.log"), GlobRule("*.log"))
        self.assertEqual(GlobRule.parse(r"\!x"), GlobRule(r"\!x"))

    def test_rule_is_frozen_and_repr_hides_compiled(self) -> None:
        rule = GlobRule("*.py")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]
        self.assertEqual(repr(rule), "GlobRule(pattern='*.py', negated=False)")

    def test_matches_ignores_negation_flag(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_parse_rules_keeps_order_and_accepts_rule_objects(self) -> None:
        rule = GlobRule("b")
        self.assertEqual(
            parse_rules(["a", rule, "!c"]),
            (GlobRule("a"), rule, GlobRule("c", negated=True)),
        )
        self.assertEqual(parse_rules([]), ())


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "README.md", "src/gen/x.py", "docs/a.md"]

    def test_selects_and_sorts(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py"], self.PATHS),
            ("src/a.py", "src/b.py", "src/gen/x.py"),
        )

    def test_negation_last_match_wins(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py", "!src/gen/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )
        self.assertEqual(
            select_paths(["**/*.py", "!src/**", "src/a.py"], self.PATHS),
            ("src/a.py",),
        )

    def test_negation_before_include_has_no_effect(self) -> None:
        self.assertEqual(select_paths(["!src/a.py", "src/*.py"], self.PATHS), ("src/a.py", "src/b.py"))

    def test_only_negation_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!*.md"], self.PATHS), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())

    def test_deduplicates_and_is_order_independent(self) -> None:
        forward = select_paths(["**"], self.PATHS + self.PATHS)
        backward = select_paths(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward, tuple(sorted(self.PATHS)))

    def test_accepts_generators_and_tuples(self) -> None:
        self.assertEqual(select_paths((r for r in ["*.md"]), tuple(self.PATHS)), ("README.md",))

    def test_codepoint_sort(self) -> None:
        self.assertEqual(select_paths(["*"], ["b", "B", "a", "_"]), ("B", "_", "a", "b"))


class TestInvalidInput(unittest.TestCase):
    BAD_PATHS = [
        "",
        "/etc/passwd",
        "../x",
        "a/../b",
        "a/..",
        "./a",
        "a/./b",
        "a//b",
        "a/",
        "a\nb",
        "a\n",
        "a\x00b",
        "a\tb",
        "a\x7f",
        "a\x85b",
    ]
    BAD_PATTERNS = BAD_PATHS + [
        "a**",
        "**b/c",
        "x/***",
        "[abc",
        "[]",
        "[!]",
        "[z-a]",
        "a\\",
        "[a-\\",
        "a/[b/c]",
    ]

    def test_validate_path_accepts_good(self) -> None:
        self.assertEqual(validate_path("src/a b/.hidden"), "src/a b/.hidden")

    def test_bad_paths(self) -> None:
        for path in self.BAD_PATHS:
            with self.subTest(path=path):
                with self.assertRaises(GlobError):
                    validate_path(path)
                with self.assertRaises(GlobError):
                    glob_match("**", path)
                with self.assertRaises(GlobError):
                    select_paths([], ["ok", path])

    def test_bad_patterns(self) -> None:
        for pattern in self.BAD_PATTERNS:
            with self.subTest(pattern=pattern):
                with self.assertRaises(GlobError):
                    GlobRule(pattern)
                with self.assertRaises(GlobError):
                    GlobRule.parse("!" + pattern)
                with self.assertRaises(GlobError):
                    select_paths(["ok", pattern], ["ok"])

    def test_bare_negation_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule.parse("!")

    def test_wrong_types(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value):
                with self.assertRaises(GlobError):
                    validate_path(value)  # type: ignore[arg-type]
                with self.assertRaises(GlobError):
                    GlobRule.parse(value)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_bare_strings_are_not_lists(self) -> None:
        with self.assertRaises(GlobError):
            select_paths("*", ["a"])
        with self.assertRaises(GlobError):
            select_paths(["*"], "a")
        with self.assertRaises(GlobError):
            select_paths(["*"], None)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            parse_rules(b"*")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
