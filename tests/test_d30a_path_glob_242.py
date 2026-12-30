import dataclasses
import unittest

from repo_ready.d30a_path_glob_242 import (
    GlobError,
    GlobRule,
    compile_pattern,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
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
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src/b.py", "a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b.py"], ["src/x/a.py"])
        self.assert_matches("*", ["a", "abc"], ["a/b"])
        self.assert_matches("a*b", ["ab", "axxb"], ["a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file12.txt"])
        self.assert_matches("a?b", ["axb"], ["a/b"])

    def test_brackets(self) -> None:
        self.assert_matches("v[0-9].txt", ["v0.txt", "v9.txt"], ["va.txt", "v10.txt"])
        self.assert_matches("[abc]", ["a", "c"], ["d"])
        self.assert_matches("[!abc]", ["d", "z"], ["a"])
        self.assert_matches("[^abc]", ["d"], ["b"])
        self.assert_matches("[]a]", ["]", "a"], ["b"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches(r"[\]]", ["]"], ["a"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a.b+(c)", ["a.b+(c)"], ["axb+(c)", "a.bb(c)"])
        self.assert_matches("[.$]", ["$"], ["x"])

    def test_escapes(self) -> None:
        self.assert_matches(r"a\*b", ["a*b"], ["axb"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])
        self.assert_matches(r"\!x", ["!x"], ["x"])

    def test_double_star(self) -> None:
        self.assert_matches("**/*.py", ["a.py", "x/a.py", "x/y/a.py"], ["a.txt", "x/a.txt"])
        self.assert_matches("src/**/test_*.py", ["src/test_a.py", "src/x/y/test_a.py"], ["test_a.py"])
        self.assert_matches("src/**", ["src/a", "src/a/b"], ["src", "lib/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])
        self.assert_matches("a/**/b/**/c", ["a/b/c", "a/x/b/y/z/c"], ["a/c", "a/b/x"])

    def test_leading_dot_needs_explicit_match(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", ["xenv"], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches("**/*.yml", ["ci.yml"], [".github/ci.yml", ".ci.yml"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches(".github/**", [".github/ci.yml"], [".github/.hidden"])
        self.assert_matches(r"\.env", [".env"], [])
        self.assert_matches("a*", ["a.b"], [])

    def test_dotfiles_option(self) -> None:
        self.assertTrue(match_path("*", ".env", dotfiles=True))
        self.assertTrue(match_path("**/*.yml", ".github/ci.yml", dotfiles=True))
        self.assertTrue(match_path("src/**", "src/.cache/x", dotfiles=True))

    def test_match_is_whole_string(self) -> None:
        self.assertFalse(match_path("a", "ab"))
        self.assertFalse(match_path("b", "ab"))
        self.assertIsNone(compile_pattern("a").fullmatch("a\n"))


class TestInvalidInputs(unittest.TestCase):
    BAD_SHAPES = [
        "",
        "/abs",
        "a//b",
        "a/",
        "./a",
        "a/./b",
        "../a",
        "a/..",
        "..",
        ".",
        "a\nb",
        "a\n",
        "a\x00b",
        "a\tb",
        "a\x7f",
    ]

    def test_paths_rejected(self) -> None:
        for path in self.BAD_SHAPES:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)
            with self.subTest(path=path), self.assertRaises(GlobError):
                match_path("**", path)

    def test_patterns_rejected(self) -> None:
        for pattern in self.BAD_SHAPES:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_malformed_glob_syntax(self) -> None:
        for pattern in ["[abc", "[", "[]", "[!]", "a/[b", "a\\", "[a\\", "[z-a]", "a**", "**b", "a/***/b", "**/**"]:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_escaped_slash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("a\\/b")

    def test_non_string_values(self) -> None:
        for value in [None, 1, b"a", ["a"]]:
            with self.subTest(value=value):
                with self.assertRaises(GlobError):
                    validate_path(value)  # type: ignore[arg-type]
                with self.assertRaises(GlobError):
                    compile_pattern(value)  # type: ignore[arg-type]
                with self.assertRaises(GlobError):
                    parse_rule(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestRules(unittest.TestCase):
    def test_parse_plain_and_negated(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule(r"\!x")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!x"))

    def test_empty_negation_rejected(self) -> None:
        for text in ["", "!"]:
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)

    def test_negated_rule_with_bad_pattern_rejected(self) -> None:
        for text in ["!/abs", "!../x", "!a//b", "![x"]:
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)

    def test_rule_flags_must_be_bool(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("a", dotfiles="yes")  # type: ignore[arg-type]

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_matches_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("**").matches("../etc/passwd")

    def test_parse_rules(self) -> None:
        self.assertEqual(parse_rules([]), ())
        self.assertEqual(
            parse_rules(["a", "!b"]),
            (GlobRule("a"), GlobRule("b", negated=True)),
        )
        with self.assertRaises(GlobError):
            parse_rules("abc")
        with self.assertRaises(GlobError):
            parse_rules(["a", ""])


class TestSortPaths(unittest.TestCase):
    def test_sorted_by_segment_and_deduplicated(self) -> None:
        self.assertEqual(
            sort_paths(["b", "a/b", "a-b", "a/a", "a/b", "a"]),
            ("a", "a/a", "a/b", "a-b", "b"),
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(GlobError):
            sort_paths("abc")
        with self.assertRaises(GlobError):
            sort_paths(["ok", "../bad"])


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "tests/test_a.py",
        "src/pkg/b.py",
        "src/pkg/a.py",
        "README.md",
        "src/pkg/data.json",
        ".github/ci.py",
    ]

    def test_include_only(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py"]),
            ("src/pkg/a.py", "src/pkg/b.py", "tests/test_a.py"),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py", "!tests/**"]),
            ("src/pkg/a.py", "src/pkg/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!src/**", "src/pkg/a.py"]
        self.assertEqual(
            select_paths(self.PATHS, rules),
            ("src/pkg/a.py", "tests/test_a.py"),
        )

    def test_leading_negation_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!**"]), ())

    def test_dotfiles(self) -> None:
        self.assertIn(".github/ci.py", select_paths(self.PATHS, ["**/*.py"], dotfiles=True))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(self.PATHS, []), ())

    def test_deterministic_regardless_of_order(self) -> None:
        forward = select_paths(self.PATHS, ["**"], dotfiles=True)
        backward = select_paths(list(reversed(self.PATHS)) + self.PATHS, ["**"], dotfiles=True)
        self.assertEqual(forward, backward)
        self.assertEqual(forward, sort_paths(self.PATHS))

    def test_rejects_traversal_and_bad_rules(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a", "../b"], ["**"])
        with self.assertRaises(GlobError):
            select_paths(["a"], ["!"])
        with self.assertRaises(GlobError):
            select_paths(["a"], "**")
        with self.assertRaises(GlobError):
            select_paths("a", ["**"])


if __name__ == "__main__":
    unittest.main()
