import dataclasses
import unittest

from repo_ready.d30b_path_glob_222 import (
    GlobError,
    GlobMatcher,
    GlobRule,
    compile_pattern,
    match_path,
    parse_rule,
    select_paths,
    validate_path,
)


class TestSegmentWildcards(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/a.pyc"))
        self.assertFalse(match_path("src/a.py", "lib/src/a.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(match_path("*.py", "a.py"))
        self.assertTrue(match_path("*.py", ".py"))
        self.assertTrue(match_path("src/*", "src/a"))
        self.assertFalse(match_path("*.py", "src/a.py"))
        self.assertFalse(match_path("src/*", "src/a/b"))

    def test_question_mark(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_classes(self) -> None:
        self.assertTrue(match_path("[abc].txt", "b.txt"))
        self.assertFalse(match_path("[abc].txt", "d.txt"))
        self.assertTrue(match_path("file[0-9]", "file7"))
        self.assertFalse(match_path("file[0-9]", "filex"))
        self.assertTrue(match_path("[!a]", "b"))
        self.assertTrue(match_path("[^a]", "b"))
        self.assertFalse(match_path("[!a]", "a"))

    def test_negated_class_never_matches_slash(self) -> None:
        self.assertFalse(match_path("a[!x]b", "a/b"))

    def test_bracket_literal_edge_characters(self) -> None:
        self.assertTrue(match_path("[]]", "]"))
        self.assertTrue(match_path("[!]]", "a"))
        self.assertFalse(match_path("[!]]", "]"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[-a]", "-"))
        self.assertTrue(match_path("[\\]]", "]"))

    def test_escapes(self) -> None:
        self.assertTrue(match_path("\\*.py", "*.py"))
        self.assertFalse(match_path("\\*.py", "a.py"))
        self.assertTrue(match_path("a\\?", "a?"))
        self.assertTrue(match_path("\\[x]", "[x]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(match_path("a.b", "axb"))


class TestGlobstar(unittest.TestCase):
    def test_leading_globstar_matches_any_depth(self) -> None:
        for path in ("a.py", "x/a.py", "x/y/z/a.py"):
            self.assertTrue(match_path("**/a.py", path), path)
        self.assertFalse(match_path("**/a.py", "x/ba.py"))

    def test_middle_globstar_matches_zero_or_more(self) -> None:
        for path in ("src/test.py", "src/a/test.py", "src/a/b/test.py"):
            self.assertTrue(match_path("src/**/test.py", path), path)
        self.assertFalse(match_path("src/**/test.py", "lib/test.py"))

    def test_trailing_globstar_requires_a_child(self) -> None:
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertTrue(match_path("src/**", "src/a/b/c"))
        self.assertFalse(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "srcx/a"))

    def test_lone_globstar_matches_everything(self) -> None:
        for path in ("a", "a/b", ".hidden/x"):
            self.assertTrue(match_path("**", path), path)

    def test_consecutive_globstars(self) -> None:
        self.assertTrue(match_path("**/**/c", "c"))
        self.assertTrue(match_path("a/**/**/c", "a/b/c"))


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py", negated=False))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule("\\!keep")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!keep"))

    def test_rule_is_frozen_and_ignores_regex_in_equality(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]
        self.assertEqual(hash(rule), hash(GlobRule("a")))

    def test_last_matching_rule_wins(self) -> None:
        matcher = GlobMatcher.from_rules(["src/**", "!**/*.tmp", "src/keep.tmp"])
        self.assertTrue(matcher.matches("src/a.py"))
        self.assertFalse(matcher.matches("src/b.tmp"))
        self.assertTrue(matcher.matches("src/keep.tmp"))
        self.assertFalse(matcher.matches("docs/a.py"))

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(["!*.py"], ["a.py", "b.txt"]), ())

    def test_empty_rules_and_paths(self) -> None:
        self.assertEqual(select_paths([], ["a", "b"]), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(GlobMatcher().rules, ())

    def test_matcher_accepts_rule_objects(self) -> None:
        matcher = GlobMatcher((GlobRule("*.py"), GlobRule("b.py", negated=True)))
        self.assertEqual(matcher.select(["a.py", "b.py"]), ("a.py",))

    def test_matcher_normalizes_rules_to_tuple(self) -> None:
        matcher = GlobMatcher([GlobRule("a")])  # type: ignore[arg-type]
        self.assertEqual(matcher.rules, (GlobRule("a"),))


class TestSelectOrdering(unittest.TestCase):
    PATHS = ["b/z.py", "a-b.py", "a/b.py", "a/b.py", "c.txt", "A.py"]

    def test_sorted_by_segments_and_deduplicated(self) -> None:
        self.assertEqual(
            select_paths(["**/*.py"], self.PATHS),
            ("A.py", "a/b.py", "a-b.py", "b/z.py"),
        )

    def test_independent_of_input_order(self) -> None:
        expected = select_paths(["**"], self.PATHS)
        self.assertEqual(select_paths(["**"], list(reversed(self.PATHS))), expected)
        self.assertEqual(select_paths(["**"], iter(self.PATHS)), expected)
        self.assertEqual(len(expected), 5)


class TestInvalidPatterns(unittest.TestCase):
    def assert_invalid(self, pattern: object) -> None:
        with self.assertRaises(GlobError, msg=repr(pattern)):
            compile_pattern(pattern)  # type: ignore[arg-type]

    def test_rejected_patterns(self) -> None:
        for pattern in (
            "",
            "/abs",
            "a//b",
            "a/",
            "./a",
            "a/../b",
            "..",
            "**/..",
            "\\.\\.",
            "a**",
            "**b",
            "a/***/b",
            "[abc",
            "[]",
            "[!]",
            "a[b/c]",
            "[z-a]",
            "a\\",
            "[a\\",
            "a\nb",
            "a\n",
            "a\x00",
            "a\x7f",
            "a\x85",
            "[[:alpha:]]",
            "!a",
        ):
            with self.subTest(pattern=pattern):
                self.assert_invalid(pattern)

    def test_rejected_types(self) -> None:
        for pattern in (None, 1, b"a", ["a"]):
            with self.subTest(pattern=pattern):
                self.assert_invalid(pattern)

    def test_wildcard_dot_segments_are_allowed(self) -> None:
        self.assertTrue(match_path(".?", ".a"))
        self.assertTrue(match_path(".*", ".git"))

    def test_rule_validation(self) -> None:
        for rule in ("!", "!!a", "!/a", "!a/.."):
            with self.subTest(rule=rule), self.assertRaises(GlobError):
                parse_rule(rule)
        with self.assertRaises(GlobError):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestInvalidPaths(unittest.TestCase):
    def test_rejected_paths(self) -> None:
        for path in ("", "/etc/passwd", "a//b", "a/", ".", "..", "../a", "a/./b", "a/..", "a\n", "a\tb", "a\x9fb"):
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_rejected_path_types(self) -> None:
        for path in (None, 3, b"a"):
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)  # type: ignore[arg-type]

    def test_valid_paths_pass_through(self) -> None:
        for path in ("a", ".hidden", "a/b.c/..d", "with space/x"):
            self.assertEqual(validate_path(path), path)

    def test_matching_rejects_bad_paths(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "../secret")
        with self.assertRaises(GlobError):
            GlobMatcher.from_rules(["**"]).matches("/abs")

    def test_select_rejects_any_bad_path(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["**"], ["ok", "a/../b"])

    def test_collections_must_not_be_bare_strings(self) -> None:
        with self.assertRaises(GlobError):
            select_paths("**", ["a"])
        with self.assertRaises(GlobError):
            select_paths(["**"], "a")
        with self.assertRaises(GlobError):
            select_paths(["**"], 5)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobMatcher(("*.py",))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
