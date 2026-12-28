import unittest

from repo_ready.d28f_path_glob_212 import (
    GlobRule,
    PathGlobError,
    compile_rules,
    match_path,
    select_paths,
)


class TestMatchPath(unittest.TestCase):
    def test_wildcards_stay_within_a_segment(self) -> None:
        cases = [
            ("*.py", "a.py", True),
            ("*.py", "src/a.py", False),
            ("src/*.py", "src/a.py", True),
            ("src/?.py", "src/a.py", True),
            ("src/?.py", "src/ab.py", False),
            ("src/[ab].py", "src/b.py", True),
            ("src/[!ab].py", "src/b.py", False),
            ("src/[!ab].py", "src/c.py", True),
            ("src/a.py", "src/a.py", True),
            ("src/a.py", "src/A.py", False),
            ("src", "src/a.py", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        cases = [
            ("**", "a", True),
            ("**", "a/b/c", True),
            ("**/*.py", "a.py", True),
            ("**/*.py", "a/b/c.py", True),
            ("src/**", "src/a/b", True),
            ("src/**", "src", True),
            ("src/**/test_*.py", "src/test_x.py", True),
            ("src/**/test_*.py", "src/a/b/test_x.py", True),
            ("src/**/test_*.py", "lib/a/test_x.py", False),
            ("a/**/b/**/c", "a/b/c", True),
            ("a/**/b/**/c", "a/x/b/y/z/c", True),
            ("a/**/b/**/c", "a/x/c", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_double_star_inside_a_segment_is_a_plain_star(self) -> None:
        self.assertTrue(match_path("a**b", "axyb"))
        self.assertFalse(match_path("a**b", "ax/yb"))

    def test_hidden_names_need_an_explicit_dot(self) -> None:
        cases = [
            ("*", ".env", False),
            ("?env", ".env", False),
            ("[.]env", ".env", False),
            ("**/*.py", ".git/hook.py", False),
            ("**", ".git", False),
            (".*", ".env", True),
            (".git/**/*.py", ".git/hooks/x.py", True),
            ("*", "a.env", True),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_unclosed_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("a[b", "a[b"))
        self.assertFalse(match_path("a[b", "ab"))

    def test_deep_patterns_do_not_blow_up(self) -> None:
        pattern = "/".join(["**"] * 20 + ["z"])
        self.assertFalse(match_path(pattern, "/".join(["a"] * 30)))
        self.assertTrue(match_path(pattern, "/".join(["a"] * 30 + ["z"])))

    def test_rejects_malformed_and_traversal_inputs(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "../x",
            "a/../b",
            "a/..",
            "./a",
            "a//b",
            "a/",
            "a\\b",
            "..\\x",
            "a\x00b",
        ]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(PathGlobError):
                    match_path(value, "a")
                with self.assertRaises(PathGlobError):
                    match_path("**", value)

    def test_rejects_non_string_inputs(self) -> None:
        for value in (None, 3, b"a", ["a"]):
            with self.subTest(value=value):
                with self.assertRaises(PathGlobError):
                    match_path(value, "a")
                with self.assertRaises(PathGlobError):
                    match_path("*", value)


class TestGlobRule(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("src/**"), GlobRule("src/**"))
        self.assertEqual(GlobRule.parse("!src/**"), GlobRule("src/**", negate=True))
        self.assertEqual(GlobRule.parse("!!x"), GlobRule("!x", negate=True))

    def test_str_round_trips(self) -> None:
        for text in ("a/*.py", "!a/*.py"):
            with self.subTest(text=text):
                self.assertEqual(str(GlobRule.parse(text)), text)

    def test_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negate=True).matches("a.py"))

    def test_segments_are_derived(self) -> None:
        self.assertEqual(GlobRule("a/**/b").segments, ("a", "**", "b"))

    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_rejects_invalid_rules(self) -> None:
        for text in ("!", "!/abs", "!../x", None):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negate=1)  # type: ignore[arg-type]


class TestCompileRules(unittest.TestCase):
    def test_keeps_order_and_accepts_rules(self) -> None:
        existing = GlobRule("b", negate=True)
        self.assertEqual(
            compile_rules(["a", existing, "!c"]),
            (GlobRule("a"), existing, GlobRule("c", negate=True)),
        )

    def test_empty(self) -> None:
        self.assertEqual(compile_rules([]), ())

    def test_rejects_bad_collections(self) -> None:
        for patterns in ("*.py", b"*.py", None, 5, ["ok", 7]):
            with self.subTest(patterns=patterns), self.assertRaises(PathGlobError):
                compile_rules(patterns)  # type: ignore[arg-type]


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "tests/test_a.py",
        "src/pkg/gen/c.py",
        "src/pkg-extra/d.py",
        ".github/ci.py",
    ]

    def test_selects_and_sorts_by_segment(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py"]),
            ("src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py", "src/pkg-extra/d.py", "tests/test_a.py"),
        )

    def test_negation_excludes_and_last_rule_wins(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!src/pkg/gen/**", "!**/b.py"]),
            ("src/pkg/a.py", "src/pkg-extra/d.py"),
        )
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!src/pkg/**", "src/pkg/b.py"]),
            ("src/pkg/b.py", "src/pkg-extra/d.py"),
        )

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!**"]), ())

    def test_hidden_paths_need_explicit_rules(self) -> None:
        self.assertEqual(select_paths(self.PATHS, [".github/*"]), (".github/ci.py",))
        self.assertNotIn(".github/ci.py", select_paths(self.PATHS, ["**"]))

    def test_deterministic_and_deduplicated(self) -> None:
        forward = select_paths(self.PATHS + self.PATHS, ["**"])
        backward = select_paths(list(reversed(self.PATHS)), ["**"])
        self.assertEqual(forward, backward)
        self.assertEqual(len(forward), len(set(forward)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(self.PATHS, []), ())
        self.assertEqual(select_paths((), ()), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(select_paths((p for p in ["b", "a"]), (r for r in ["*"])), ("a", "b"))

    def test_rejects_malformed_paths_even_if_unselected(self) -> None:
        for path in ("../secret", "/abs", "", "a//b", 3, None, ["a"]):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                select_paths(["ok.py", path], ["*.md"])  # type: ignore[list-item]

    def test_rejects_bad_collections(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths("a.py", ["*"])
        with self.assertRaises(PathGlobError):
            select_paths(["a.py"], "*")
        with self.assertRaises(PathGlobError):
            select_paths(None, ["*"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
