import dataclasses
import unittest

from repo_ready.d30a_path_glob_202 import (
    GlobError,
    GlobRule,
    compile_rules,
    filter_paths,
    match_path,
    sort_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(match_path(pattern, path), f"{pattern!r} should match {path!r}")
        for path in other:
            self.assertFalse(match_path(pattern, path), f"{pattern!r} should not match {path!r}")

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src", "x/src/a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("*.py", ["a.py", "py.py"], ["src/a.py", "a.pyc"])
        self.assert_matches("src/*", ["src/a", "src/b.txt"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("?.txt", ["a.txt"], ["ab.txt", ".txt", "a/b.txt"])

    def test_bracket_classes(self) -> None:
        self.assert_matches("[abc].md", ["a.md", "c.md"], ["d.md", "ab.md"])
        self.assert_matches("[a-c]x", ["bx"], ["dx"])
        self.assert_matches("[!a-c]x", ["dx"], ["ax"])
        self.assert_matches("[^a]x", ["bx"], ["ax"])
        self.assert_matches("[]]x", ["]x"], ["ax"])
        self.assert_matches("[!]]x", ["ax"], ["]x"])
        self.assert_matches("[a-]x", ["ax", "-x"], ["bx"])
        self.assert_matches(r"[\]]x", ["]x"], ["ax"])

    def test_escapes_are_literal(self) -> None:
        self.assert_matches(r"\*.py", ["*.py"], ["a.py"])
        self.assert_matches(r"a\?", ["a?"], ["ab"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).d$", ["a+b(c).d$"], ["aab(c)xd"])

    def test_globstar(self) -> None:
        self.assert_matches("**/*.py", ["a.py", "src/a.py", "src/pkg/a.py"], ["src/a.txt"])
        self.assert_matches("src/**", ["src", "src/a", "src/a/b"], ["lib/a"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/x/c", "b"])
        self.assert_matches("**", ["a", "a/b/c"], [".git", "a/.env"])
        self.assert_matches("**/**/x", ["x", "a/x", "a/b/x"], ["a/y"])

    def test_leading_dot_requires_explicit_match(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", ["xenv"], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches("**/*.py", ["a/b.py"], [".venv/b.py", "a/.b.py"])
        self.assert_matches("**/.env", [".env", "a/.env"], [".git/.env"])
        self.assert_matches("a*", ["a.b"], [])

    def test_unicode(self) -> None:
        self.assert_matches("dé?/*.txt", ["déj/ü.txt"], ["de/ü.txt"])

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("*.PY", "a.py"))


class TestGlobRule(unittest.TestCase):
    def test_parse_positive_and_negated(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = GlobRule.parse(r"\!a")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!a"))

    def test_double_bang_negates_literal_bang(self) -> None:
        rule = GlobRule.parse("!!a")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.matches("!a"))

    def test_rule_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_repr_hides_compiled_state(self) -> None:
        self.assertEqual(repr(GlobRule("a")), "GlobRule(pattern='a', negated=False)")

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_compile_rules_preserves_order(self) -> None:
        self.assertEqual(
            compile_rules(["b", "!a", "c"]),
            (GlobRule("b"), GlobRule("a", True), GlobRule("c")),
        )
        self.assertEqual(compile_rules([]), ())


class TestInvalidPatterns(unittest.TestCase):
    BAD_PATTERNS = [
        "",
        "/abs/*.py",
        "src/",
        "a//b",
        "../x",
        "a/../b",
        "a/..",
        "./a",
        "a/./b",
        "a**",
        "**b",
        "a/***/b",
        "[abc",
        "[]",
        "[!]",
        "[z-a]",
        "a\\",
        "[a\\",
        "[/]",
        "a\nb",
        "a\n",
        "a\rb",
        "a\x00b",
    ]

    def test_rejects_malformed_patterns(self) -> None:
        for pattern in self.BAD_PATTERNS:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobRule(pattern)

    def test_rejects_malformed_rules(self) -> None:
        for rule in ["!", "!/a", "!../a", "!a\n"] + self.BAD_PATTERNS:
            with self.subTest(rule=rule), self.assertRaises(GlobError):
                GlobRule.parse(rule)

    def test_rejects_non_string_patterns(self) -> None:
        for value in [None, 1, b"a", ["a"]]:
            with self.subTest(value=value), self.assertRaises(GlobError):
                GlobRule(value)  # type: ignore[arg-type]
            with self.subTest(rule=value), self.assertRaises(GlobError):
                GlobRule.parse(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            match_path("[", "a")


class TestInvalidPaths(unittest.TestCase):
    BAD_PATHS = [
        "",
        "/etc/passwd",
        "..",
        "../a",
        "a/../../b",
        "a/..",
        ".",
        "./a",
        "a//b",
        "a/",
        "a\\b",
        "..\\a",
        "a\n",
        "a\rb",
        "a\x00",
    ]

    def test_rejects_malformed_paths(self) -> None:
        for path in self.BAD_PATHS:
            with self.subTest(path=path):
                with self.assertRaises(GlobError):
                    validate_path(path)
                with self.assertRaises(GlobError):
                    match_path("**", path)

    def test_traversal_message(self) -> None:
        with self.assertRaisesRegex(GlobError, "parent directory"):
            validate_path("a/../b")

    def test_rejects_non_string_paths(self) -> None:
        for value in [None, 3, b"a", ("a",)]:
            with self.subTest(value=value), self.assertRaises(GlobError):
                validate_path(value)  # type: ignore[arg-type]

    def test_valid_path_returned(self) -> None:
        self.assertEqual(validate_path("a/.b/c..d"), "a/.b/c..d")


class TestSortPaths(unittest.TestCase):
    def test_sorts_by_segment_and_dedupes(self) -> None:
        self.assertEqual(
            sort_paths(["b", "a-b", "a/b", "a", "a/b"]),
            ("a", "a/b", "a-b", "b"),
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(sort_paths(p for p in ["z", "y"]), ("y", "z"))

    def test_rejects_bad_collections(self) -> None:
        for value in ["abc", b"abc", None, 5]:
            with self.subTest(value=value), self.assertRaises(GlobError):
                sort_paths(value)  # type: ignore[arg-type]

    def test_rejects_bad_member(self) -> None:
        for members in [["a", "../b"], ["a", None], ["", "a"]]:
            with self.subTest(members=members), self.assertRaises(GlobError):
                sort_paths(members)  # type: ignore[arg-type]


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/a.py",
        "src/pkg/test_b.py",
        "docs/index.md",
        ".hidden/x.py",
    ]

    def test_positive_rules(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py"], self.PATHS),
            ("src/a.py", "src/pkg/b.py", "src/pkg/test_b.py"),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py", "!**/test_*.py"], self.PATHS),
            ("src/a.py", "src/pkg/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/pkg/**", "src/pkg/test_*.py"]
        self.assertEqual(filter_paths(rules, self.PATHS), ("src/a.py", "src/pkg/test_b.py"))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(["!*.md"], self.PATHS), ())

    def test_explicit_hidden_rule(self) -> None:
        self.assertEqual(filter_paths([".hidden/*"], self.PATHS), (".hidden/x.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())

    def test_deterministic_order_and_dedupe(self) -> None:
        forward = filter_paths(["**"], self.PATHS + ["README.md"])
        backward = filter_paths(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            forward,
            ("README.md", "docs/index.md", "src/a.py", "src/pkg/b.py", "src/pkg/test_b.py"),
        )

    def test_invalid_inputs(self) -> None:
        cases = [
            ("*.py", self.PATHS),
            (["*.py", ""], self.PATHS),
            (["*.py", None], self.PATHS),
            (["../*"], self.PATHS),
            (["*.py"], "a.py"),
            (["*.py"], ["a.py", "/b.py"]),
            (["*.py"], ["a.py", "x/../b.py"]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(GlobError):
                filter_paths(rules, paths)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
