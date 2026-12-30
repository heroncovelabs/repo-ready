import dataclasses
import unittest

from repo_ready.d30a_path_glob_162 import (
    GlobError,
    GlobRule,
    is_selected,
    parse_rules,
    select_paths,
    validate_path,
)


def matches(pattern: str, path: str) -> bool:
    return GlobRule(pattern).matches(path)


class TestSegmentWildcards(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(matches("src/a.py", "src/a.py"))
        self.assertFalse(matches("src/a.py", "src/b.py"))
        self.assertFalse(matches("src", "src/a.py"))

    def test_star_stays_in_segment(self) -> None:
        self.assertTrue(matches("src/*.py", "src/a.py"))
        self.assertTrue(matches("*", "a"))
        self.assertFalse(matches("*", "a/b"))
        self.assertFalse(matches("src/*.py", "src/pkg/a.py"))

    def test_star_matches_empty(self) -> None:
        self.assertTrue(matches("a*", "a"))

    def test_question_mark(self) -> None:
        self.assertTrue(matches("?.txt", "a.txt"))
        self.assertFalse(matches("?.txt", "ab.txt"))
        self.assertFalse(matches("?.txt", ".txt"))

    def test_bracket_sets_and_ranges(self) -> None:
        self.assertTrue(matches("v[0-9].txt", "v7.txt"))
        self.assertFalse(matches("v[0-9].txt", "vx.txt"))
        self.assertTrue(matches("[abc]", "b"))
        self.assertTrue(matches("[a-]", "-"))

    def test_negated_bracket(self) -> None:
        for pattern in ("[!a]", "[^a]"):
            self.assertTrue(matches(pattern, "b"))
            self.assertFalse(matches(pattern, "a"))

    def test_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(matches("[]a]", "]"))
        self.assertTrue(matches("[!]]", "x"))
        self.assertFalse(matches("[!]]", "]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(matches("a+b(c).{d}$", "a+b(c).{d}$"))
        self.assertFalse(matches("a.b", "axb"))
        self.assertTrue(matches("[.^]", "^"))

    def test_backslash_escapes(self) -> None:
        self.assertTrue(matches(r"\*", "*"))
        self.assertFalse(matches(r"\*", "a"))
        self.assertTrue(matches(r"\[x]", "[x]"))

    def test_unopened_close_bracket_is_literal(self) -> None:
        self.assertTrue(matches("a]", "a]"))
        self.assertFalse(matches("a]", "a"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(matches("*.PY", "a.py"))


class TestHiddenNames(unittest.TestCase):
    def test_wildcards_skip_leading_dot(self) -> None:
        for pattern in ("*", "?env", "[.]env", "**"):
            self.assertFalse(matches(pattern, ".env"), pattern)

    def test_literal_dot_matches(self) -> None:
        self.assertTrue(matches(".*", ".env"))
        self.assertTrue(matches(r"\.env", ".env"))

    def test_globstar_skips_hidden_directories(self) -> None:
        self.assertFalse(matches("**/*.py", ".git/hook.py"))
        self.assertTrue(matches(".git/**", ".git/hooks/pre"))

    def test_dot_inside_name_is_ordinary(self) -> None:
        self.assertTrue(matches("*", "a.b"))


class TestGlobstar(unittest.TestCase):
    def test_zero_or_more_segments(self) -> None:
        for path in ("a.py", "x/a.py", "x/y/z/a.py"):
            self.assertTrue(matches("**/a.py", path), path)

    def test_middle_globstar(self) -> None:
        self.assertTrue(matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(matches("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertFalse(matches("src/**/test_*.py", "lib/test_a.py"))

    def test_trailing_globstar(self) -> None:
        self.assertTrue(matches("docs/**", "docs"))
        self.assertTrue(matches("docs/**", "docs/a/b.md"))
        self.assertFalse(matches("docs/**", "doc/a"))

    def test_repeated_globstar(self) -> None:
        self.assertTrue(matches("**/**/a", "a"))
        self.assertTrue(matches("**/x/**/a", "p/x/q/r/a"))
        self.assertFalse(matches("**/x/**/a", "p/q/a"))

    def test_deep_path_is_fast(self) -> None:
        deep = "/".join(["d"] * 200) + "/f"
        self.assertFalse(matches("**/**/**/**/g", deep))
        self.assertTrue(matches("**/**/**/f", deep))


class TestRules(unittest.TestCase):
    def test_parse_negation(self) -> None:
        self.assertEqual(GlobRule.parse("!a/*"), GlobRule("a/*", negated=True))
        self.assertEqual(GlobRule.parse("a/*"), GlobRule("a/*"))

    def test_escaped_bang_is_literal(self) -> None:
        rule = GlobRule.parse(r"\!x")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!x"))

    def test_parse_rules_keeps_order_and_duplicates(self) -> None:
        rules = parse_rules(["a", "!b", "a"])
        self.assertEqual([r.pattern for r in rules], ["a", "b", "a"])
        self.assertEqual([r.negated for r in rules], [False, True, False])

    def test_rule_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GlobRule("a").negated = True  # type: ignore[misc]

    def test_last_match_wins(self) -> None:
        rules = parse_rules(["**/*.py", "!tests/**", "tests/keep.py"])
        self.assertTrue(is_selected("src/a.py", rules))
        self.assertFalse(is_selected("tests/b.py", rules))
        self.assertTrue(is_selected("tests/keep.py", rules))
        self.assertFalse(is_selected("README.md", rules))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertFalse(is_selected("a", ()))

    def test_only_negations_select_nothing(self) -> None:
        self.assertFalse(is_selected("a", parse_rules(["!a"])))


class TestSelectPaths(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        paths = ["src/b.py", "src/a.py", "src/b.py", "docs/x.md"]
        self.assertEqual(select_paths(paths, ["**/*.py"]), ("src/a.py", "src/b.py"))

    def test_sorts_by_segment(self) -> None:
        paths = ["a-b", "a/b", "a/c", "a"]
        self.assertEqual(select_paths(paths, ["**"]), ("a", "a/b", "a/c", "a-b"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        paths = ["z/1", "a/2", "m/3", "a/1"]
        expected = select_paths(paths, ["*/*"])
        self.assertEqual(select_paths(reversed(paths), ["*/*"]), expected)
        self.assertEqual(select_paths(iter(sorted(paths)), ["*/*"]), expected)

    def test_negation_rules(self) -> None:
        paths = ["a.log", "keep.log", "b.txt", "logs/x.log"]
        rules = ["*.log", "logs/**", "!keep.log"]
        self.assertEqual(select_paths(paths, rules), ("a.log", "logs/x.log"))

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())
        self.assertEqual(select_paths(["a"], []), ())

    def test_unicode_paths(self) -> None:
        self.assertEqual(select_paths(["dé/ü.txt"], ["d?/*.txt"]), ("dé/ü.txt",))


class TestValidation(unittest.TestCase):
    BAD_PATHS = (
        "",
        "/etc/passwd",
        "..",
        "../a",
        "a/../b",
        "a/..",
        ".",
        "./a",
        "a/./b",
        "a//b",
        "a/",
        "a\n",
        "a\x00b",
        "a\tb",
        "a\x7f",
        "a\x85",
    )

    def test_validate_path_accepts_valid(self) -> None:
        self.assertEqual(validate_path("a/.hidden/b..c"), "a/.hidden/b..c")
        self.assertEqual(validate_path("..a/b.."), "..a/b..")

    def test_bad_paths(self) -> None:
        for path in self.BAD_PATHS:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_bad_paths_in_select_reject_whole_call(self) -> None:
        for path in self.BAD_PATHS:
            with self.subTest(path=path), self.assertRaises(GlobError):
                select_paths(["ok", path], ["**"])

    def test_bad_path_in_matches(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("**").matches("../x")
        with self.assertRaises(GlobError):
            is_selected("../x", parse_rules(["**"]))

    def test_bad_patterns(self) -> None:
        bad = self.BAD_PATHS + (
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "[[:alpha:]]",
            "a\\",
            "**/../x",
        )
        for pattern in bad:
            with self.subTest(pattern=pattern):
                with self.assertRaises(GlobError):
                    GlobRule.parse(pattern)
                with self.assertRaises(GlobError):
                    GlobRule.parse("!" + pattern)

    def test_bad_negations(self) -> None:
        for text in ("!", "!!a"):
            with self.subTest(text=text), self.assertRaises(GlobError):
                GlobRule.parse(text)

    def test_wrong_types(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule.parse(None)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule(b"a")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            validate_path(3)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            select_paths([3], ["**"])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            is_selected("a", ["a"])  # type: ignore[list-item]

    def test_single_string_instead_of_sequence(self) -> None:
        with self.assertRaises(GlobError):
            parse_rules("**")
        with self.assertRaises(GlobError):
            select_paths("abc", ["**"])
        with self.assertRaises(GlobError):
            select_paths(["a"], None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
