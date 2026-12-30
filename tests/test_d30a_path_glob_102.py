import dataclasses
import unittest

from repo_ready.d30a_path_glob_102 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    RuleSet,
    compile_pattern,
    filter_paths,
    match_path,
    parse_rule,
    sort_paths,
    validate_path,
)


class TestSegmentWildcards(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_path("src/app.py", "src/app.py"))
        self.assertFalse(match_path("src/app.py", "src/app.pyc"))
        self.assertFalse(match_path("src/app.py", "lib/src/app.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(match_path("*.py", "app.py"))
        self.assertTrue(match_path("*.py", ".py"))
        self.assertFalse(match_path("*.py", "src/app.py"))
        self.assertTrue(match_path("src/*", "src/app.py"))
        self.assertFalse(match_path("src/*", "src/pkg/app.py"))

    def test_question_mark(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_dotfiles_match_like_other_names(self) -> None:
        self.assertTrue(match_path("*", ".env"))
        self.assertTrue(match_path("**/*.cfg", "a/.hidden/x.cfg"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(1).txt", "a+b(1).txt"))
        self.assertFalse(match_path("a.b", "axb"))
        self.assertTrue(match_path("$^{x}|", "$^{x}|"))

    def test_escapes(self) -> None:
        self.assertTrue(match_path(r"\*.txt", "*.txt"))
        self.assertFalse(match_path(r"\*.txt", "a.txt"))
        self.assertTrue(match_path(r"what\?", "what?"))
        self.assertFalse(match_path(r"what\?", "whatx"))
        self.assertTrue(match_path(r"\[a]", "[a]"))
        self.assertTrue(match_path(r"\*\*", "**"))


class TestBrackets(unittest.TestCase):
    def test_set_and_range(self) -> None:
        self.assertTrue(match_path("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_path("file[0-9].txt", "filex.txt"))
        self.assertTrue(match_path("[abc]", "b"))
        self.assertFalse(match_path("[abc]", "d"))

    def test_range_boundaries(self) -> None:
        for name in ("a", "m", "z"):
            self.assertTrue(match_path("[a-z]", name))
        self.assertFalse(match_path("[a-z]", "A"))
        self.assertTrue(match_path("[a-a]", "a"))

    def test_negation(self) -> None:
        for pattern in ("[!a]", "[^a]"):
            self.assertTrue(match_path(pattern, "b"))
            self.assertFalse(match_path(pattern, "a"))

    def test_negated_bracket_never_matches_slash(self) -> None:
        self.assertFalse(match_path("a[!x]b", "a/b"))

    def test_literal_closing_bracket_and_dash(self) -> None:
        self.assertTrue(match_path("[]a]", "]"))
        self.assertTrue(match_path("[!]]", "x"))
        self.assertFalse(match_path("[!]]", "]"))
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[-a]", "-"))
        self.assertTrue(match_path(r"[\]]", "]"))
        self.assertTrue(match_path("[\\^]", "^"))

    def test_malformed_brackets(self) -> None:
        for pattern in ("[", "[abc", "[]", "[!]", "a[b/c]", "[z-a]", "[[:alpha:]]", "[a\\"):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)


class TestRecursive(unittest.TestCase):
    def test_leading(self) -> None:
        for path in ("b.py", "a/b.py", "a/x/b.py"):
            self.assertTrue(match_path("**/b.py", path), path)
        self.assertFalse(match_path("**/b.py", "ab.py"))

    def test_middle_matches_zero_or_more_segments(self) -> None:
        for path in ("a/b", "a/x/b", "a/x/y/b"):
            self.assertTrue(match_path("a/**/b", path), path)
        self.assertFalse(match_path("a/**/b", "ab"))
        self.assertFalse(match_path("a/**/b", "a/xb"))
        self.assertFalse(match_path("a/**/b", "xa/b"))

    def test_trailing(self) -> None:
        for path in ("a", "a/b", "a/b/c"):
            self.assertTrue(match_path("a/**", path), path)
        self.assertFalse(match_path("a/**", "ab"))
        self.assertFalse(match_path("a/**", "b/a"))

    def test_alone_matches_everything(self) -> None:
        for path in ("a", "a/b", ".git/config"):
            self.assertTrue(match_path("**", path), path)

    def test_repeated_recursive_segments_collapse(self) -> None:
        self.assertEqual(compile_pattern("a/**/**/b").pattern, compile_pattern("a/**/b").pattern)
        self.assertTrue(match_path("**/**", "x/y"))

    def test_combined_with_wildcards(self) -> None:
        self.assertTrue(match_path("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_path("src/**/test_*.py", "src/pkg/sub/test_b.py"))
        self.assertFalse(match_path("src/**/test_*.py", "src/pkg/a_test.py"))

    def test_double_star_inside_segment_is_rejected(self) -> None:
        for pattern in ("a**", "**b", "a/x**y/b", "***"):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)


class TestPatternValidation(unittest.TestCase):
    def test_rejects_traversal(self) -> None:
        for pattern in ("..", "../x", "a/../b", "a/..", "**/..", r"\.\./x", r"a/.\."):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError) as ctx:
                compile_pattern(pattern)
            self.assertIn("..", str(ctx.exception))

    def test_rejects_malformed_shapes(self) -> None:
        for pattern in ("", "/abs", "a//b", "a/", "./a", "a/./b", "a\n", "a\x00b", "\t"):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_rejects_non_string(self) -> None:
        for pattern in (None, 1, b"a", ["a"]):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)  # type: ignore[arg-type]

    def test_dangling_escape(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("abc\\")

    def test_length_boundary(self) -> None:
        self.assertTrue(match_path("a" * MAX_LENGTH, "a" * MAX_LENGTH))
        with self.assertRaises(GlobError):
            compile_pattern("a" * (MAX_LENGTH + 1))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestPathValidation(unittest.TestCase):
    def test_returns_valid_path(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")
        self.assertEqual(validate_path(".github/x..y"), ".github/x..y")

    def test_rejects_traversal_and_malformed(self) -> None:
        bad = (
            "",
            "..",
            "../etc/passwd",
            "a/../../b",
            "a/..",
            "/etc/passwd",
            "a//b",
            "a/",
            "./a",
            "a/./b",
            "a\\..\\b",
            "a\n",
            "a\rb",
            "a\x7f",
            "a" * (MAX_LENGTH + 1),
        )
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_rejects_non_string(self) -> None:
        for path in (None, 3, b"a"):
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)  # type: ignore[arg-type]

    def test_matching_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            match_path("**", "../secret")
        with self.assertRaises(GlobError):
            match_path("*", "")

    def test_length_boundary(self) -> None:
        self.assertEqual(len(validate_path("a" * MAX_LENGTH)), MAX_LENGTH)


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule(r"\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))
        negated = parse_rule(r"!\!x")
        self.assertTrue(negated.negated)
        self.assertTrue(negated.matches("!x"))

    def test_invalid_rules(self) -> None:
        for text in ("!", "", "!!", "!../x", None, 5):
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)  # type: ignore[arg-type]

    def test_rule_is_frozen_and_validates_flag(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]
        with self.assertRaises(GlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_repr_hides_compiled_regex(self) -> None:
        self.assertEqual(repr(GlobRule("a")), "GlobRule(pattern='a', negated=False)")


class TestRuleSet(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = RuleSet.from_patterns(["src/**", "!**/*.pyc", "src/keep.pyc"])
        self.assertTrue(rules.is_included("src/a.py"))
        self.assertFalse(rules.is_included("src/cache/a.pyc"))
        self.assertTrue(rules.is_included("src/keep.pyc"))
        self.assertFalse(rules.is_included("docs/a.md"))

    def test_negation_only_includes_nothing(self) -> None:
        self.assertFalse(RuleSet.from_patterns(["!*"]).is_included("a"))

    def test_empty_rules_and_paths(self) -> None:
        self.assertEqual(RuleSet().filter(["a", "b"]), ())
        self.assertEqual(filter_paths([], ["a"]), ())
        self.assertEqual(filter_paths(["**"], []), ())

    def test_filter_sorts_and_deduplicates(self) -> None:
        paths = ["b.py", "a-b/x.py", "a/b.py", "b.py", "a/README.md", "A.py"]
        self.assertEqual(
            filter_paths(["**/*.py"], paths),
            ("A.py", "a/b.py", "a-b/x.py", "b.py"),
        )

    def test_filter_is_order_independent(self) -> None:
        paths = ["z/1", "a/2", "m/3", "a/1"]
        forward = filter_paths(["**", "!m/**"], paths)
        self.assertEqual(forward, filter_paths(["**", "!m/**"], list(reversed(paths))))
        self.assertEqual(forward, ("a/1", "a/2", "z/1"))

    def test_filter_rejects_any_bad_path(self) -> None:
        for paths in (["a", "../b"], ["a", None], ["/etc/passwd"], [""]):
            with self.subTest(paths=paths), self.assertRaises(GlobError):
                filter_paths(["**"], paths)  # type: ignore[list-item]

    def test_rejects_bad_containers(self) -> None:
        with self.assertRaises(GlobError):
            RuleSet.from_patterns("*.py")
        with self.assertRaises(GlobError):
            RuleSet.from_patterns(5)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            RuleSet.from_patterns(["*.py", None])  # type: ignore[list-item]
        with self.assertRaises(GlobError):
            RuleSet(("*.py",))  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            RuleSet("abc")  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            RuleSet(5)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            filter_paths(["*"], "abc")
        with self.assertRaises(GlobError):
            filter_paths(["*"], 7)  # type: ignore[arg-type]

    def test_rules_are_normalized_to_tuple(self) -> None:
        rules = RuleSet([GlobRule("a")])  # type: ignore[arg-type]
        self.assertEqual(rules.rules, (GlobRule("a"),))
        self.assertEqual(rules, RuleSet.from_patterns(iter(["a"])))


class TestSortPaths(unittest.TestCase):
    def test_segment_order(self) -> None:
        self.assertEqual(sort_paths(["a-b", "a/b", "a", "a/a/z"]), ("a", "a/a/z", "a/b", "a-b"))

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(GlobError):
            sort_paths(["a", ".."])


if __name__ == "__main__":
    unittest.main()
