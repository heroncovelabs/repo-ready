import dataclasses
import unittest

from repo_ready.d30b_path_glob_042 import (
    GlobRule,
    PathGlobError,
    compile_pattern,
    filter_paths,
    match_path,
    parse_rule,
    parse_rules,
    sort_key,
    validate_path,
)


class TestSegmentWildcards(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(match_path(path, [pattern]), f"{pattern!r} should match {path!r}")
        for path in other:
            self.assertFalse(match_path(path, [pattern]), f"{pattern!r} should not match {path!r}")

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a_py", "src/a.pyc", "a.py"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("*.py", ["a.py", ".py", ".hidden.py"], ["src/a.py", "a.pyc"])
        self.assert_matches("src/*", ["src/a", "src/.env"], ["src", "src/a/b"])

    def test_question_mark(self) -> None:
        self.assert_matches("file?.txt", ["file1.txt", "fileA.txt"], ["file.txt", "file12.txt"])
        self.assert_matches("a?b", ["axb"], ["a/b"])

    def test_bracket_sets_and_ranges(self) -> None:
        self.assert_matches("v[0-9].txt", ["v0.txt", "v9.txt"], ["va.txt", "v10.txt"])
        self.assert_matches("[abc]", ["a", "c"], ["d", "ab"])
        self.assert_matches("[a-c-]", ["b", "-"], ["d"])

    def test_range_spanning_slash_never_matches_separator(self) -> None:
        self.assert_matches("a[.-0]b", ["a.b", "a0b"], ["a/b"])

    def test_negated_brackets(self) -> None:
        self.assert_matches("[!a]x", ["bx", "-x"], ["ax"])
        self.assert_matches("[^0-9]", ["z"], ["5"])
        self.assert_matches("a[!b]c", ["axc"], ["abc", "a/c"])

    def test_bracket_literal_specials(self) -> None:
        self.assert_matches("[]]", ["]"], ["a"])
        self.assert_matches("[!]]", ["a"], ["]"])
        self.assert_matches("[*?]", ["*", "?"], ["a"])
        self.assert_matches(r"[\]a]", ["]", "a"], ["b"])

    def test_escapes(self) -> None:
        self.assert_matches(r"\*.txt", ["*.txt"], ["a.txt"])
        self.assert_matches(r"a\?", ["a?"], ["ab"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).{d}$", ["a+b(c).{d}$"], ["aab(c)x{d}"])

    def test_unicode(self) -> None:
        self.assert_matches("dokumente/ü*.md", ["dokumente/über.md"], ["dokumente/uber.md"])


class TestRecursiveWildcard(unittest.TestCase):
    def test_only_double_star_matches_everything(self) -> None:
        for path in ("a", "a/b", "a/b/c.txt"):
            self.assertTrue(match_path(path, ["**"]))

    def test_leading_double_star(self) -> None:
        rules = ["**/test_*.py"]
        self.assertTrue(match_path("test_a.py", rules))
        self.assertTrue(match_path("tests/test_a.py", rules))
        self.assertTrue(match_path("a/b/c/test_a.py", rules))
        self.assertFalse(match_path("tests/a_test.py", rules))

    def test_middle_double_star_matches_zero_or_more(self) -> None:
        rules = ["src/**/mod.py"]
        self.assertTrue(match_path("src/mod.py", rules))
        self.assertTrue(match_path("src/a/mod.py", rules))
        self.assertTrue(match_path("src/a/b/mod.py", rules))
        self.assertFalse(match_path("srcx/mod.py", rules))
        self.assertFalse(match_path("lib/src/mod.py", rules))

    def test_trailing_double_star_requires_a_child(self) -> None:
        rules = ["build/**"]
        self.assertTrue(match_path("build/x", rules))
        self.assertTrue(match_path("build/x/y.o", rules))
        self.assertFalse(match_path("build", rules))
        self.assertFalse(match_path("builder/x", rules))

    def test_repeated_double_star_collapses(self) -> None:
        self.assertEqual(compile_pattern("a/**/**/b").pattern, compile_pattern("a/**/b").pattern)
        self.assertTrue(match_path("a/b", ["a/**/**/b"]))
        self.assertTrue(match_path("x/y", ["**/**"]))

    def test_double_star_inside_segment_is_rejected(self) -> None:
        for pattern in ("a**", "**b", "a/x**y/c", "***"):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                parse_rule(pattern)


class TestNegation(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/**/*.pyc", "src/keep/*.pyc"]
        self.assertTrue(match_path("src/a.py", rules))
        self.assertFalse(match_path("src/a.pyc", rules))
        self.assertTrue(match_path("src/keep/b.pyc", rules))

    def test_no_matching_rule_means_unselected(self) -> None:
        self.assertFalse(match_path("docs/a.md", ["src/**"]))
        self.assertFalse(match_path("docs/a.md", []))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertFalse(match_path("a.txt", ["!*.txt"]))
        self.assertFalse(match_path("a.md", ["!*.txt"]))

    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("!*.log"), GlobRule("*.log", negated=True))
        self.assertEqual(parse_rule("*.log"), GlobRule("*.log"))
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", negated=True))
        self.assertTrue(parse_rule("!x").matches("x"))

    def test_bare_negation_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathGlobError, "must not be empty"):
            parse_rule("!")

    def test_glob_rule_objects_are_accepted(self) -> None:
        rules = parse_rules(["**", "!*.tmp"])
        self.assertEqual(rules, (GlobRule("**"), GlobRule("*.tmp", negated=True)))
        self.assertFalse(match_path("a.tmp", rules))
        self.assertTrue(match_path("a.txt", [rules[0], "!b.txt"]))

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]


class TestFilterPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "src/a.pyc", "README.md", "src/sub/c.py", "src-x/d.py"]

    def test_filters_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["src/**/*.py"]),
            ("src/a.py", "src/b.py", "src/sub/c.py"),
        )

    def test_sorting_is_segment_wise(self) -> None:
        self.assertEqual(filter_paths(["a-b", "a/b", "a"], ["**"]), ("a", "a/b", "a-b"))
        self.assertLess(sort_key("a/b"), sort_key("a-b"))

    def test_order_independent_and_deduplicated(self) -> None:
        rules = ["**", "!**/*.pyc"]
        forward = filter_paths(self.PATHS + self.PATHS, rules)
        backward = filter_paths(list(reversed(self.PATHS)), rules)
        self.assertEqual(forward, backward)
        self.assertEqual(len(forward), len(set(forward)))
        self.assertNotIn("src/a.pyc", forward)

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(filter_paths(iter(["b", "a"]), ["*"]), ("a", "b"))
        self.assertEqual(filter_paths(("x",), ("x",)), ("x",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_any_malformed_path_rejects_the_call(self) -> None:
        with self.assertRaisesRegex(PathGlobError, "traverse"):
            filter_paths(["ok.txt", "../secret"], ["**"])

    def test_single_character_boundaries(self) -> None:
        self.assertEqual(filter_paths(["a", "b", "ab"], ["?"]), ("a", "b"))


class TestValidation(unittest.TestCase):
    BAD_VALUES = [
        "",
        "/abs",
        "/",
        "a//b",
        "a/",
        "..",
        "../a",
        "a/../b",
        "a/..",
        ".",
        "./a",
        "a/./b",
        "a\nb",
        "a\n",
        "a\x00b",
        "a\tb",
        "a\x7f",
        "a\x85b",
    ]

    def test_invalid_paths(self) -> None:
        for path in self.BAD_VALUES:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                match_path(path, ["**"])

    def test_invalid_patterns(self) -> None:
        for pattern in self.BAD_VALUES:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                parse_rule(pattern)
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                parse_rule("!" + pattern)

    def test_dot_names_are_not_traversal(self) -> None:
        for path in ("...", ".a", "a..b", "..a", "a/.git/config"):
            self.assertEqual(validate_path(path), path)

    def test_malformed_brackets_and_escapes(self) -> None:
        for pattern in ("[abc", "[", "[]", "[!]", "a[!", "x\\", "[a\\", "[z-a]", "[a-\\"):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                parse_rule(pattern)

    def test_non_string_values(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                validate_path(value)  # type: ignore[arg-type]
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                parse_rule(value)  # type: ignore[arg-type]

    def test_rules_must_be_a_sequence(self) -> None:
        for rules in ("*.py", b"*.py", None, {"*.py"}):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                match_path("a.py", rules)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            match_path("a.py", [None])  # type: ignore[list-item]

    def test_paths_must_be_an_iterable(self) -> None:
        for paths in ("a.py", b"a.py", None, 3):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                filter_paths(paths, ["**"])  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            filter_paths(["a", 1], ["**"])  # type: ignore[list-item]

    def test_glob_rule_constructor_validates(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")
        with self.assertRaises(PathGlobError):
            GlobRule("x", negated="yes")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_path("")


if __name__ == "__main__":
    unittest.main()
