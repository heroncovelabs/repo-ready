import dataclasses
import unittest

from repo_ready.d28f_path_glob_072 import (
    MAX_PATH_LENGTH,
    MAX_PATTERN_LENGTH,
    GlobRule,
    PathGlobError,
    match_glob,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)

FILES = (
    "README.md",
    ".env",
    "src/app/main.py",
    "src/app/util.py",
    "src/app/.hidden.py",
    "src/lib/deep/x/y.py",
    "tests/test_a.py",
    "docs/a.txt",
    "docs/B.txt",
)


class TestMatchGlob(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_glob("README.md", "README.md"))
        self.assertFalse(match_glob("README.md", "readme.md"))

    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(match_glob("src/*.py", "src/a.py"))
        self.assertFalse(match_glob("src/*.py", "src/app/a.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_glob("a?c", "abc"))
        self.assertFalse(match_glob("a?c", "ac"))
        self.assertFalse(match_glob("a?c", "abbc"))

    def test_bracket_set_and_range(self) -> None:
        self.assertTrue(match_glob("[ab].txt", "a.txt"))
        self.assertFalse(match_glob("[ab].txt", "c.txt"))
        self.assertTrue(match_glob("[a-c]x", "bx"))
        self.assertFalse(match_glob("[a-c]x", "dx"))

    def test_negated_bracket(self) -> None:
        self.assertTrue(match_glob("[!a]x", "bx"))
        self.assertFalse(match_glob("[!a]x", "ax"))

    def test_bracket_with_leading_close_bracket(self) -> None:
        self.assertTrue(match_glob("[]]", "]"))
        self.assertFalse(match_glob("[]]", "a"))

    def test_globstar_matches_zero_segments(self) -> None:
        self.assertTrue(match_glob("src/**/main.py", "src/main.py"))

    def test_globstar_matches_many_segments(self) -> None:
        self.assertTrue(match_glob("src/**/y.py", "src/lib/deep/x/y.py"))
        self.assertTrue(match_glob("**/*.py", "src/app/util.py"))

    def test_trailing_globstar_matches_everything_below(self) -> None:
        self.assertTrue(match_glob("docs/**", "docs/a/b/c.txt"))
        self.assertTrue(match_glob("docs/**", "docs"))  # zero segments match

    def test_globstar_alone_matches_any_visible_path(self) -> None:
        self.assertTrue(match_glob("**", "a/b/c"))

    def test_wildcard_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_glob("*", ".env"))
        self.assertFalse(match_glob("src/app/*.py", "src/app/.hidden.py"))
        self.assertFalse(match_glob("[.]env", "env"))

    def test_explicit_dot_matches_hidden(self) -> None:
        self.assertTrue(match_glob(".env", ".env"))
        self.assertTrue(match_glob(".*", ".env"))
        self.assertTrue(match_glob("src/app/.*.py", "src/app/.hidden.py"))

    def test_globstar_does_not_descend_into_hidden_segments(self) -> None:
        self.assertFalse(match_glob("**/x.py", ".git/x.py"))
        self.assertFalse(match_glob("**", "a/.hidden/b"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_glob("docs/b.txt", "docs/B.txt"))
        self.assertTrue(match_glob("docs/[A-Z].txt", "docs/B.txt"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_glob("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(match_glob("a+b(c).txt", "aab(c).txt"))

    def test_bracket_escapes_special_class_characters(self) -> None:
        with self.assertRaises(PathGlobError):
            match_glob("[\\^]x", "\\x")  # backslash is rejected in input
        self.assertTrue(match_glob("[^]x", "^x"))
        self.assertTrue(match_glob("[-]x", "-x"))


class TestSelectPaths(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], []), ())
        self.assertEqual(select_paths([], FILES), ())
        self.assertEqual(select_paths(["*"], []), ())

    def test_no_match_returns_empty_tuple(self) -> None:
        self.assertEqual(select_paths(["nope/**"], FILES), ())

    def test_results_are_sorted_and_unique(self) -> None:
        result = select_paths(["src/**", "src/app/*.py", "**/main.py"], ["src/app/main.py", "src/app/main.py", "src/a.py"])
        self.assertEqual(result, ("src/a.py", "src/app/main.py"))

    def test_output_is_sorted_by_code_point(self) -> None:
        result = select_paths(["docs/*"], ["docs/b.txt", "docs/B.txt", "docs/a.txt"])
        self.assertEqual(result, ("docs/B.txt", "docs/a.txt", "docs/b.txt"))

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        forward = select_paths(["**"], FILES)
        backward = select_paths(["**"], reversed(FILES))
        self.assertEqual(forward, backward)
        self.assertEqual(forward, tuple(sorted(f for f in FILES if not any(p.startswith(".") for p in f.split("/")))))

    def test_negation_removes_earlier_matches(self) -> None:
        result = select_paths(["src/**/*.py", "!src/app/*.py"], FILES)
        self.assertEqual(result, ("src/lib/deep/x/y.py",))

    def test_negation_before_positive_has_no_effect(self) -> None:
        result = select_paths(["!docs/**", "docs/*.txt"], FILES)
        self.assertEqual(result, ("docs/B.txt", "docs/a.txt"))

    def test_last_matching_rule_wins(self) -> None:
        result = select_paths(["docs/**", "!docs/**", "docs/a.txt"], FILES)
        self.assertEqual(result, ("docs/a.txt",))

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], FILES), ())

    def test_glob_rule_objects_and_strings_mix(self) -> None:
        rules = [GlobRule("tests/**"), "!tests/test_a.py"]
        self.assertEqual(select_paths(rules, FILES), ())
        self.assertEqual(select_paths([GlobRule("docs/*")], FILES), ("docs/B.txt", "docs/a.txt"))

    def test_rules_accept_tuple(self) -> None:
        self.assertEqual(select_paths(("README.md",), FILES), ("README.md",))


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/**"), GlobRule("src/**", negated=True))

    def test_bare_negation_is_empty_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_rule_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(b"src/**")


class TestGlobRule(unittest.TestCase):
    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_negated_default_false(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_negated_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_invalid_pattern_rejected_at_construction(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("src/[abc")


class TestValidation(unittest.TestCase):
    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_pattern_length_boundary(self) -> None:
        self.assertEqual(validate_pattern("a" * MAX_PATTERN_LENGTH), "a" * MAX_PATTERN_LENGTH)
        with self.assertRaises(PathGlobError):
            validate_pattern("a" * (MAX_PATTERN_LENGTH + 1))

    def test_path_length_boundary(self) -> None:
        self.assertEqual(validate_path("a" * MAX_PATH_LENGTH), "a" * MAX_PATH_LENGTH)
        with self.assertRaises(PathGlobError):
            validate_path("a" * (MAX_PATH_LENGTH + 1))

    def test_single_char_boundary_accepted(self) -> None:
        self.assertEqual(validate_path("a"), "a")
        self.assertEqual(validate_pattern("*"), "*")

    def test_non_str_pattern_is_type_error(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",), 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_pattern(bad)

    def test_non_str_path_is_type_error(self) -> None:
        for bad in (None, 0, b"a", ["a"], {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_path(bad)
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                match_glob("*", bad)  # type: ignore[arg-type]

    def test_match_glob_validates_pattern_type(self) -> None:
        with self.assertRaises(TypeError):
            match_glob(None, "a")  # type: ignore[arg-type]

    def test_control_characters_rejected(self) -> None:
        for bad in ("a\x00b", "a\nb", "a\tb", "a\x7fb", "a\rb"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src\\app.py")
        with self.assertRaises(PathGlobError):
            validate_pattern("src\\*")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")
        with self.assertRaises(PathGlobError):
            validate_pattern("/**")

    def test_traversal_rejected_in_path(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/.."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_traversal_rejected_in_pattern(self) -> None:
        for bad in ("../*", "src/../*", "**/..", "a/../b/**"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_traversal_rejected_by_select_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["**"], ["ok.txt", "../escape.txt"])
        with self.assertRaises(PathGlobError):
            select_paths(["../**"], FILES)

    def test_empty_and_dot_segments_rejected(self) -> None:
        for bad in ("a//b", "a/", "./a", "a/./b", "a/."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_dots_inside_names_are_fine(self) -> None:
        self.assertEqual(validate_path("a..b/c.d"), "a..b/c.d")
        self.assertEqual(validate_path("..hidden"), "..hidden")

    def test_globstar_must_be_whole_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("src/a**b")
        with self.assertRaises(PathGlobError):
            validate_pattern("**.py")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("src/[abc")
        with self.assertRaises(PathGlobError):
            validate_pattern("[!")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("[z-a]")

    def test_malformed_path_in_select_paths_rejected(self) -> None:
        for bad in ("", "a//b", "/abs", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                select_paths(["**"], [bad])

    def test_paths_must_be_iterable_not_string(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], "README.md")
        with self.assertRaises(TypeError):
            select_paths(["**"], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["**"], 5)  # type: ignore[arg-type]

    def test_path_items_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                select_paths(["**"], ["ok.txt", bad])

    def test_rules_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("**", FILES)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(None, FILES)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths({"**"}, FILES)  # type: ignore[arg-type]

    def test_rule_items_must_be_glob_rule_or_str(self) -> None:
        for bad in (None, 1, ["a"], ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                select_paths([bad], FILES)  # type: ignore[list-item]

    def test_malformed_rule_string_in_select_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["!"], FILES)
        with self.assertRaises(PathGlobError):
            select_paths(["src/[a"], FILES)

    def test_bool_is_not_accepted_as_path(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["**"], [True])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
