import unittest

from repo_ready.d30a_path_glob_112 import (
    GlobRule,
    PathGlobError,
    compile_pattern,
    glob_match,
    is_selected,
    match_paths,
    parse_rules,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def assertMatches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(glob_match(pattern, path))
        for path in non_matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(glob_match(pattern, path))

    def test_literal_matches_whole_path_only(self) -> None:
        self.assertMatches("src/a.py", ["src/a.py"], ["src/a.pyc", "xsrc/a.py", "src/a", "src/a.py/b"])

    def test_star_stays_within_segment(self) -> None:
        self.assertMatches("*.py", ["a.py", "py.py", "x.y.py"], ["src/a.py", "a.pyc"])
        self.assertMatches("src/*", ["src/a", "src/b.txt"], ["src", "src/a/b"])
        self.assertMatches("a*b", ["ab", "axxb"], ["a/b", "axbc"])

    def test_question_mark_matches_one_character(self) -> None:
        self.assertMatches("?.txt", ["a.txt"], ["ab.txt", ".txt", "a/b.txt"])

    def test_bracket_sets_and_ranges(self) -> None:
        self.assertMatches("file[0-9].txt", ["file0.txt", "file9.txt"], ["filea.txt", "file10.txt"])
        self.assertMatches("[abc]", ["a", "c"], ["d", "ab"])
        self.assertMatches("[!abc]", ["d", "-"], ["a", "c"])
        self.assertMatches("[]a]", ["]", "a"], ["b"])
        self.assertMatches("[a-]", ["a", "-"], ["b"])
        self.assertMatches("[\\]x]", ["]", "x"], ["y"])
        self.assertMatches("[^]", ["^"], ["a"])

    def test_escapes_match_literal_characters(self) -> None:
        self.assertMatches("\\*.py", ["*.py"], ["a.py"])
        self.assertMatches("a\\?", ["a?"], ["ab"])
        self.assertMatches("\\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertMatches("a+(b).py", ["a+(b).py"], ["aa(b).py", "a+b.py"])
        self.assertMatches("$x^", ["$x^"], ["x"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertMatches("**/a.py", ["a.py", "x/a.py", "x/y/z/a.py"], ["xa.py", "a.py/b"])
        self.assertMatches("src/**/test_*.py", ["src/test_a.py", "src/x/y/test_b.py"], ["test_a.py", "src/x/a.py"])
        self.assertMatches("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a", "b"])

    def test_trailing_double_star_requires_a_child(self) -> None:
        self.assertMatches("src/**", ["src/a", "src/a/b/c"], ["src", "srcx/a"])
        self.assertMatches("**", ["a", "a/b/c"], [])

    def test_leading_dot_needs_explicit_match(self) -> None:
        self.assertMatches("*", ["a", "a.b"], [".hidden"])
        self.assertMatches("?git", [], [".git"])
        self.assertMatches("[.]git", [], [".git"])
        self.assertMatches("**/*.py", ["a/b.py"], [".venv/b.py", "a/.b.py"])
        self.assertMatches("src/**", ["src/a"], ["src/.cache/a"])
        self.assertMatches(".*", [".git", ".a.b"], ["a"])
        self.assertMatches("**/.env", [".env", "a/.env"], ["a/.x/.env"])
        self.assertMatches("a*", ["a.b"], [])

    def test_exclamation_mark_is_literal_in_glob_match(self) -> None:
        self.assertMatches("!a", ["!a"], ["a"])

    def test_compile_pattern_returns_reusable_regex(self) -> None:
        regex = compile_pattern("src/*.py")
        self.assertIsNotNone(regex.fullmatch("src/a.py"))
        self.assertIsNone(regex.fullmatch("src/a/b.py"))
        self.assertEqual(compile_pattern("src/*.py").pattern, regex.pattern)


class TestInvalidPatterns(unittest.TestCase):
    def test_rejects_malformed_patterns(self) -> None:
        bad = [
            "",
            "/abs",
            "a//b",
            "a/",
            "a/../b",
            "..",
            "./a",
            "a/.",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "[a\\",
            "[a-\\",
            "trailing\\",
            "a\nb",
            "a\n",
            "a\x00",
            "a\x7f",
            "a\x85",
            "\t",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)

    def test_rejects_non_string_patterns(self) -> None:
        for pattern in (None, 1, b"*.py", ["*.py"]):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compile_pattern("")

    def test_traversal_message(self) -> None:
        with self.assertRaisesRegex(PathGlobError, r"escapes the root"):
            compile_pattern("src/../../etc/*")


class TestValidatePath(unittest.TestCase):
    def test_accepts_normalised_relative_paths(self) -> None:
        for path in ("a", "src/a.py", ".git/config", "a b/c d", "a..b", "...", "!x", "*"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_malformed_paths(self) -> None:
        bad = ["", "/etc/passwd", "a//b", "a/", ".", "./a", "a/./b", "..", "../a", "a/..", "a/../b",
               "a\\b", "..\\a", "a\n", "\na", "a\rb", "a\x00b", "a\x9fb"]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)

    def test_rejects_non_string_paths(self) -> None:
        for path in (None, 3, b"a", ("a",)):
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)  # type: ignore[arg-type]

    def test_glob_match_validates_path(self) -> None:
        with self.assertRaisesRegex(PathGlobError, "escapes the root"):
            glob_match("**", "src/../secret")


class TestGlobRule(unittest.TestCase):
    def test_parse_plain_and_negated(self) -> None:
        self.assertEqual(GlobRule.parse("*.py"), GlobRule("*.py"))
        self.assertEqual(GlobRule.parse("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(GlobRule.parse("\\!x"), GlobRule("\\!x"))

    def test_matches_ignores_negation(self) -> None:
        rule = GlobRule.parse("!tests/**")
        self.assertTrue(rule.matches("tests/a.py"))
        self.assertFalse(rule.matches("src/a.py"))
        self.assertTrue(GlobRule.parse("\\!x").matches("!x"))

    def test_is_frozen_and_hashable(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]
        self.assertEqual(len({GlobRule("a"), GlobRule("a"), GlobRule("a", negated=True)}), 2)
        self.assertEqual(repr(rule), "GlobRule(pattern='a', negated=False)")

    def test_rejects_invalid_rules(self) -> None:
        for text in ("!", "", "!/abs", "!a/../b", "!a\n", None, 7):
            with self.subTest(text=text), self.assertRaises(PathGlobError):
                GlobRule.parse(text)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_parse_rules_keeps_order_and_accepts_rule_objects(self) -> None:
        existing = GlobRule("b", negated=True)
        self.assertEqual(parse_rules(["a", existing, "!c"]), (GlobRule("a"), existing, GlobRule("c", negated=True)))
        self.assertEqual(parse_rules([]), ())
        self.assertEqual(parse_rules(iter(["a"])), (GlobRule("a"),))

    def test_parse_rules_rejects_bad_containers_and_items(self) -> None:
        for rules in ("*.py", b"*.py", None, 5, ["ok", None], ["ok", ""]):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                parse_rules(rules)  # type: ignore[arg-type]


class TestMatchPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "README.md",
        "src/pkg/a.py",
        "tests/test_a.py",
        "src/pkg/gen/c_pb2.py",
        "src/pkg/gen/c.py",
        ".venv/lib/x.py",
        "src/pkg/a.py",
    ]

    def test_selects_sorted_distinct_matches(self) -> None:
        self.assertEqual(
            match_paths(["**/*.py"], self.PATHS),
            ("src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py", "src/pkg/gen/c_pb2.py", "tests/test_a.py"),
        )

    def test_negation_and_last_match_wins(self) -> None:
        rules = ["src/**", "!src/pkg/gen/**", "src/pkg/gen/c.py"]
        self.assertEqual(match_paths(rules, self.PATHS), ("src/pkg/a.py", "src/pkg/b.py", "src/pkg/gen/c.py"))
        self.assertEqual(match_paths(["!src/**", "src/**"], self.PATHS)[:1], ("src/pkg/a.py",))
        self.assertEqual(match_paths(["src/**", "!src/**"], self.PATHS), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(match_paths(["!**"], self.PATHS), ())

    def test_ordering_is_deterministic_and_segment_aware(self) -> None:
        paths = ["a-b", "a/b", "a", "B", "a/a/z", "a.b"]
        expected = ("B", "a", "a/a/z", "a/b", "a-b", "a.b")
        self.assertEqual(match_paths(["**"], paths), expected)
        self.assertEqual(match_paths(["**"], list(reversed(paths))), expected)
        self.assertEqual(match_paths(["**"], iter(paths)), expected)

    def test_empty_inputs(self) -> None:
        self.assertEqual(match_paths([], self.PATHS), ())
        self.assertEqual(match_paths(["**"], []), ())
        self.assertEqual(match_paths([], []), ())

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["**"], ["ok", "../escape"]),
            (["**"], ["ok", "/abs"]),
            (["**"], ["ok", None]),
            (["**"], ["ok", "a\n"]),
            (["**"], "a/b"),
            (["**"], None),
            (["[a"], ["a"]),
            ("**", ["a"]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(PathGlobError):
                match_paths(rules, paths)  # type: ignore[arg-type]

    def test_invalid_path_rejected_even_if_unmatched(self) -> None:
        with self.assertRaises(PathGlobError):
            match_paths(["docs/*"], ["src/../x"])

    def test_is_selected(self) -> None:
        rules = ["*.md", "!CHANGELOG.md"]
        self.assertTrue(is_selected(rules, "README.md"))
        self.assertFalse(is_selected(rules, "CHANGELOG.md"))
        self.assertFalse(is_selected(rules, "a.py"))
        self.assertFalse(is_selected([], "README.md"))
        with self.assertRaises(PathGlobError):
            is_selected(rules, "../README.md")


if __name__ == "__main__":
    unittest.main()
