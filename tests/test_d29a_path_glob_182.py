import dataclasses
import unittest

from repo_ready.d29a_path_glob_182 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestLiteralAndWildcards(unittest.TestCase):
    def test_literal_pattern_matches_only_itself(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))
        self.assertFalse(match_path("src/a.py", "src/a.py.bak"))
        self.assertFalse(match_path("src", "src/a.py"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*.py", "src/.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(match_path("a*", "a"))
        self.assertTrue(match_path("*", "anything"))

    def test_question_mark_matches_exactly_one_character(self) -> None:
        self.assertTrue(match_path("f?o", "foo"))
        self.assertFalse(match_path("f?o", "fo"))
        self.assertFalse(match_path("f?o", "fooo"))
        self.assertFalse(match_path("a?/b", "a/b"))

    def test_question_mark_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("a?b", "a/b"))

    def test_bracket_set_and_range(self) -> None:
        self.assertTrue(match_path("file[abc].txt", "fileb.txt"))
        self.assertFalse(match_path("file[abc].txt", "filed.txt"))
        self.assertTrue(match_path("v[0-9].md", "v7.md"))
        self.assertFalse(match_path("v[0-9].md", "vx.md"))

    def test_negated_bracket_set(self) -> None:
        self.assertTrue(match_path("x[!0-9]", "xa"))
        self.assertFalse(match_path("x[!0-9]", "x5"))
        self.assertTrue(match_path("x[^0-9]", "xa"))
        self.assertFalse(match_path("x[^0-9]", "x5"))

    def test_closing_bracket_first_is_literal(self) -> None:
        self.assertTrue(match_path("a[]]", "a]"))
        self.assertTrue(match_path("a[!]]", "ab"))
        self.assertFalse(match_path("a[!]]", "a]"))

    def test_trailing_hyphen_in_set_is_literal(self) -> None:
        self.assertTrue(match_path("a[b-]", "a-"))
        self.assertTrue(match_path("a[b-]", "ab"))

    def test_backslash_escapes_metacharacters(self) -> None:
        self.assertTrue(match_path("a\\*b", "a*b"))
        self.assertFalse(match_path("a\\*b", "axb"))
        self.assertTrue(match_path("a\\?", "a?"))
        self.assertTrue(match_path("\\[x\\]", "[x]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a.b+c(d)", "a.b+c(d)"))
        self.assertFalse(match_path("a.b", "axb"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("**/x", "x"))
        self.assertTrue(match_path("a/**/b", "a/b"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("a/**/b", "a/x/y/z/b"))
        self.assertFalse(match_path("a/**/b", "a/x/y/c"))

    def test_trailing_double_star_matches_subtree_and_base(self) -> None:
        self.assertTrue(match_path("a/**", "a"))
        self.assertTrue(match_path("a/**", "a/b"))
        self.assertTrue(match_path("a/**", "a/b/c/d"))
        self.assertFalse(match_path("a/**", "b/a"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/*.py", "a.py"))
        self.assertTrue(match_path("**/*.py", "pkg/sub/a.py"))
        self.assertFalse(match_path("**/*.py", "pkg/sub/a.txt"))

    def test_only_double_star(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_inside_segment_is_rejected(self) -> None:
        for bad in ("a**", "**b", "a/x**y/b", "***"):
            with self.subTest(pattern=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_backtracking_across_double_star(self) -> None:
        self.assertTrue(match_path("**/a/**/a/**/c", "a/a/x/a/c/d/c"))
        self.assertFalse(match_path("**/a/**/a/**/c", "a/x/c"))

    def test_deep_path_does_not_hit_recursion_limit(self) -> None:
        deep = "/".join(["d"] * 5000) + "/target.txt"
        self.assertTrue(match_path("**/target.txt", deep))
        self.assertTrue(match_path("**", deep))


class TestParseRule(unittest.TestCase):
    def test_plain_pattern_is_positive(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_leading_bang_negates(self) -> None:
        rule = parse_rule("!src/gen/**")
        self.assertEqual(rule, GlobRule("src/gen/**", negated=True))
        self.assertTrue(rule.matches("src/gen/x.py"))

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_rule_is_frozen_dataclass(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_rule_rejects_wrong_field_types(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule(b"a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", negated=None)  # type: ignore[arg-type]

    def test_rule_validates_pattern_on_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../x")
        with self.assertRaises(PathGlobError):
            GlobRule("")


class TestSelectPaths(unittest.TestCase):
    PATHS = ("src/a.py", "src/b.txt", "src/gen/c.py", "docs/readme.md", "top.py")

    def test_single_positive_rule(self) -> None:
        self.assertEqual(select_paths(["**/*.py"], self.PATHS), ("src/a.py", "src/gen/c.py", "top.py"))

    def test_negation_removes_matches(self) -> None:
        self.assertEqual(
            select_paths(["src/**", "!src/gen/**"], self.PATHS),
            ("src/a.py", "src/b.txt"),
        )

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(
            select_paths(["!src/**", "src/a.py"], self.PATHS),
            ("src/a.py",),
        )
        self.assertEqual(
            select_paths(["src/**", "!src/a.py", "src/a.py"], self.PATHS),
            ("src/a.py", "src/b.txt", "src/gen/c.py"),
        )

    def test_unmatched_paths_are_excluded(self) -> None:
        self.assertEqual(select_paths(["lib/**"], self.PATHS), ())

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_accepts_glob_rule_objects(self) -> None:
        rules = [GlobRule("**", negated=False), GlobRule("docs/**", negated=True)]
        self.assertIn("src/a.py", select_paths(rules, self.PATHS))
        self.assertNotIn("docs/readme.md", select_paths(rules, self.PATHS))

    def test_output_is_sorted_and_unique(self) -> None:
        result = select_paths(["**"], ["b", "a", "a", "c/z", "c/a"])
        self.assertEqual(result, ("a", "b", "c/a", "c/z"))

    def test_output_independent_of_path_order(self) -> None:
        rules = ["**/*.py", "!src/gen/**"]
        forward = select_paths(rules, self.PATHS)
        backward = select_paths(rules, list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)

    def test_empty_rules_or_paths_yield_empty_tuple(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())
        self.assertEqual(select_paths([], []), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(select_paths((r for r in ["**"]), (p for p in ["a"])), ("a",))

    def test_rejects_string_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("**", ["a"])
        with self.assertRaises(TypeError):
            select_paths(["**"], "a")

    def test_rejects_bytes_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], b"a")

    def test_rejects_none_collections(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], None)  # type: ignore[arg-type]

    def test_rejects_non_iterable_collections(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(5, ["a"])  # type: ignore[arg-type]

    def test_rejects_malformed_rule_records(self) -> None:
        for bad in (None, 1, b"**", ["**"], ("**",)):
            with self.subTest(rule=bad), self.assertRaises(TypeError):
                select_paths([bad], ["a"])  # type: ignore[list-item]

    def test_rejects_malformed_path_records(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",), True):
            with self.subTest(path=bad), self.assertRaises(TypeError):
                select_paths(["**"], [bad])  # type: ignore[list-item]

    def test_malformed_record_rejected_even_when_it_cannot_match(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["lib/**"], ["a", None])  # type: ignore[list-item]

    def test_invalid_path_rejected_even_when_no_rule_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["lib/**"], ["a", "../escape"])

    def test_invalid_rule_string_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["src/[a"], ["src/a"])


class TestTraversalAndPathValidation(unittest.TestCase):
    def test_rejects_parent_segments(self) -> None:
        for bad in ("..", "../x", "a/../b", "a/..", "a/b/../../c"):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                validate_path(bad)
            with self.subTest(pattern=bad), self.assertRaises(PathGlobError):
                match_path(bad, "a")

    def test_rejects_absolute_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")
        with self.assertRaises(PathGlobError):
            match_path("/etc/*", "/etc/passwd")
        with self.assertRaises(PathGlobError):
            validate_pattern("/etc/*")

    def test_rejects_dot_and_empty_segments(self) -> None:
        for bad in (".", "./a", "a/./b", "a//b", "a/", "a/."):
            with self.subTest(path=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")
        with self.assertRaises(PathGlobError):
            validate_pattern("")
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_rejects_nul_characters(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")
        with self.assertRaises(PathGlobError):
            validate_pattern("a\x00")

    def test_rejects_non_str_path_and_pattern(self) -> None:
        for bad in (None, 1, b"a", ["a"], True):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    validate_path(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    validate_pattern(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    match_path(bad, "a")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    match_path("a", bad)  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class Tricky(str):
            pass

        with self.assertRaises(TypeError):
            validate_path(Tricky("a"))

    def test_valid_paths_pass_through_unchanged(self) -> None:
        self.assertEqual(validate_path("a/b.c"), "a/b.c")
        self.assertEqual(validate_path(".hidden"), ".hidden")
        self.assertEqual(validate_path("..name"), "..name")
        self.assertEqual(validate_pattern("**/*"), "**/*")


class TestMalformedPatterns(unittest.TestCase):
    def test_unclosed_bracket(self) -> None:
        for bad in ("a[", "a[]", "a[!", "[a-"):
            with self.subTest(pattern=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_negated_bracket_closed_only_by_first_literal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[!]")  # ']' right after '!' is literal, so unclosed

    def test_reversed_range(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("[z-a]")

    def test_trailing_backslash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("abc\\")
        with self.assertRaises(PathGlobError):
            validate_pattern("[a\\")

    def test_bracket_cannot_span_separator(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[/]")

    def test_empty_segment_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a//b")

    def test_malformed_pattern_raises_even_for_match(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("a[", "a[")


class TestBoundaries(unittest.TestCase):
    def test_single_character_path(self) -> None:
        self.assertTrue(match_path("?", "a"))
        self.assertFalse(match_path("?", "ab"))

    def test_long_segment(self) -> None:
        name = "x" * 10000
        self.assertTrue(match_path("*", name))
        self.assertTrue(match_path("x*x", name))
        self.assertFalse(match_path("x*y", name))

    def test_many_segments_with_star_star_is_fast(self) -> None:
        path = "/".join(["a"] * 2000)
        self.assertTrue(match_path("**/a/**/a/**", path))
        self.assertFalse(match_path("**/b/**", path))

    def test_pattern_is_not_a_prefix_match(self) -> None:
        self.assertFalse(match_path("src", "src/x"))
        self.assertFalse(match_path("src/x", "src"))


if __name__ == "__main__":
    unittest.main()
