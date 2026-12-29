import unittest

from repo_ready.d29a_path_glob_162 import (
    GlobError,
    GlobRule,
    GlobTraversalError,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
    validate_path,
)


class TestMatchLiteralAndWildcards(unittest.TestCase):
    def test_exact_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertTrue(match_path("src/*.py", "src/x.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(match_path("a*", "a"))

    def test_question_matches_exactly_one_character(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))

    def test_question_does_not_cross_separator(self) -> None:
        self.assertFalse(match_path("a?b", "a/b"))

    def test_bracket_set(self) -> None:
        self.assertTrue(match_path("file[ab].txt", "filea.txt"))
        self.assertTrue(match_path("file[ab].txt", "fileb.txt"))
        self.assertFalse(match_path("file[ab].txt", "filec.txt"))

    def test_bracket_range(self) -> None:
        self.assertTrue(match_path("v[0-9].txt", "v7.txt"))
        self.assertFalse(match_path("v[0-9].txt", "vx.txt"))

    def test_bracket_negated_with_bang(self) -> None:
        self.assertFalse(match_path("[!a]x", "ax"))
        self.assertTrue(match_path("[!a]x", "bx"))

    def test_bracket_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("[]]", "]"))
        self.assertFalse(match_path("[]]", "a"))

    def test_bracket_dash_at_end_is_literal(self) -> None:
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[a-]", "a"))

    def test_backslash_escapes_metacharacter(self) -> None:
        self.assertTrue(match_path(r"a\*b", "a*b"))
        self.assertFalse(match_path(r"a\*b", "axb"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+(b).c", "a+(b).c"))
        self.assertFalse(match_path("a+(b).c", "aab.c"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("README.md", "readme.md"))

    def test_wildcards_match_non_ascii(self) -> None:
        self.assertTrue(match_path("*.txt", "naïve.txt"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_one_segment(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/pkg/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_double_star_trailing(self) -> None:
        self.assertTrue(match_path("src/**", "src/x/y"))
        self.assertTrue(match_path("src/**", "src/x"))

    def test_double_star_alone_matches_everything_visible(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_double_star_does_not_match_other_prefix(self) -> None:
        self.assertFalse(match_path("src/**/a.py", "lib/a.py"))

    def test_double_star_inside_segment_acts_as_star(self) -> None:
        self.assertTrue(match_path("a**b", "axxb"))
        self.assertFalse(match_path("a**b", "ax/xb"))

    def test_double_star_in_middle_backtracks(self) -> None:
        self.assertTrue(match_path("a/**/b/**/c.txt", "a/b/x/b/c.txt"))
        self.assertFalse(match_path("a/**/b/**/c.txt", "a/x/c.txt"))


class TestLeadingDotRule(unittest.TestCase):
    def test_star_does_not_match_hidden_file(self) -> None:
        self.assertFalse(match_path("*", ".env"))

    def test_question_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("?env", ".env"))

    def test_explicit_dot_pattern_matches_hidden_file(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))

    def test_double_star_does_not_descend_into_hidden_directory(self) -> None:
        self.assertFalse(match_path("**/x.py", ".git/x.py"))
        self.assertFalse(match_path("**", ".git/config"))

    def test_hidden_segment_below_visible_dir_is_skipped(self) -> None:
        self.assertFalse(match_path("src/**/x.py", "src/.cache/x.py"))

    def test_explicit_hidden_directory_is_matchable(self) -> None:
        self.assertTrue(match_path(".github/**/*.yml", ".github/workflows/ci.yml"))

    def test_dot_inside_name_is_not_hidden(self) -> None:
        self.assertTrue(match_path("*", "a.b"))


class TestValidation(unittest.TestCase):
    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("")

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("", "a")

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a\x00b")

    def test_nul_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a\x00", "a")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("/etc/passwd")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("/src/*.py", "src/a.py")

    def test_dot_dot_path_rejected(self) -> None:
        with self.assertRaises(GlobTraversalError):
            validate_path("src/../../etc")

    def test_dot_dot_pattern_rejected(self) -> None:
        with self.assertRaises(GlobTraversalError):
            match_path("../*", "a")

    def test_traversal_is_a_glob_error(self) -> None:
        self.assertTrue(issubclass(GlobTraversalError, GlobError))
        self.assertTrue(issubclass(GlobError, ValueError))

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a/")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("./a")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a[bc", "a")

    def test_empty_bracket_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a[]", "a")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("[z-a]", "a")

    def test_lone_backslash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            match_path("a\\", "a")

    def test_bytes_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(b"a")

    def test_none_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(None)

    def test_list_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            validate_path(["a"])

    def test_non_str_pattern_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            match_path(["a"], "a")  # type: ignore[arg-type]

    def test_non_str_match_path_argument_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            match_path("a", 1)  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class Tag(str):
            pass

        with self.assertRaises(TypeError):
            validate_path(Tag("a"))


class TestGlobRule(unittest.TestCase):
    def test_default_is_positive(self) -> None:
        rule = GlobRule("src/**")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("src/a.py"))

    def test_rule_matches_uses_pattern(self) -> None:
        self.assertFalse(GlobRule("src/*.py").matches("lib/a.py"))

    def test_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_non_str_pattern_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(None)  # type: ignore[arg-type]

    def test_non_bool_negated_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]

    def test_invalid_pattern_rejected_at_construction(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a[")

    def test_traversal_pattern_rejected_at_construction(self) -> None:
        with self.assertRaises(GlobTraversalError):
            GlobRule("../a")

    def test_equality_by_value(self) -> None:
        self.assertEqual(GlobRule("a", True), GlobRule("a", negated=True))


class TestParseRule(unittest.TestCase):
    def test_plain_rule_is_positive(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_bang_prefix_negates(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_double_bang_keeps_literal_bang(self) -> None:
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", True))

    def test_escaped_bang_is_literal_pattern(self) -> None:
        self.assertEqual(parse_rule(r"\!x"), GlobRule(r"\!x", False))
        self.assertTrue(match_path(r"\!x", "!x"))

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_empty_rule_is_rejected(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")

    def test_non_str_rule_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_bytes_rule_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(b"a")  # type: ignore[arg-type]


class TestParseRules(unittest.TestCase):
    def test_preserves_order(self) -> None:
        self.assertEqual(
            parse_rules(["a/**", "!a/b", "a/b/c"]),
            (GlobRule("a/**"), GlobRule("a/b", True), GlobRule("a/b/c")),
        )

    def test_empty_sequence_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_string_instead_of_sequence_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules("a/**")  # type: ignore[arg-type]

    def test_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(None)  # type: ignore[arg-type]

    def test_bad_element_is_rejected_even_at_end(self) -> None:
        with self.assertRaises(GlobError):
            parse_rules(["a", "b[", "c"])

    def test_list_element_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(["a", ["b"]])  # type: ignore[list-item]


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/x.md", "src/gen/g.py", "README.md"]

    def test_positive_rule_selects_matches(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["src/*.py"]), ("src/a.py", "src/b.py"))

    def test_output_is_sorted_by_code_point(self) -> None:
        self.assertEqual(
            select_paths(["b", "B", "a", "_"], ["*"]),
            ("B", "_", "a", "b"),
        )

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(select_paths(["a", "a", "a"], ["a"]), ("a",))

    def test_negation_removes_later_matches(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!src/gen/**"]),
            ("src/a.py", "src/b.py"),
        )

    def test_last_matching_rule_wins_re_include(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["src/**", "!src/**", "src/a.py"]),
            ("src/a.py",),
        )

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(
            select_paths(["src/a.py"], ["!src/**", "src/**"]),
            ("src/a.py",),
        )

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, []), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())

    def test_only_negated_rules_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!**"]), ())

    def test_accepts_glob_rule_objects(self) -> None:
        self.assertEqual(
            select_paths(["a/x", "a/y"], [GlobRule("a/*"), GlobRule("a/y", True)]),
            ("a/x",),
        )

    def test_mixed_strings_and_objects(self) -> None:
        self.assertEqual(
            select_paths(["a/x", "a/y"], ["a/*", GlobRule("a/y", negated=True)]),
            ("a/x",),
        )

    def test_hidden_files_need_explicit_rule(self) -> None:
        paths = [".env", "app.py"]
        self.assertEqual(select_paths(paths, ["*"]), ("app.py",))
        self.assertEqual(select_paths(paths, ["*", ".*"]), (".env", "app.py"))

    def test_generator_input_is_accepted(self) -> None:
        self.assertEqual(select_paths((p for p in ["a", "b"]), ["a"]), ("a",))

    def test_tuple_of_rules_is_accepted(self) -> None:
        self.assertEqual(select_paths(["a"], ("a",)), ("a",))

    def test_invalid_path_rejected_even_when_no_rules(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["ok", ""], [])

    def test_traversal_path_rejected_even_when_no_rules(self) -> None:
        with self.assertRaises(GlobTraversalError):
            select_paths(["ok", "a/../b"], [])

    def test_invalid_rule_rejected_even_when_no_paths(self) -> None:
        with self.assertRaises(GlobError):
            select_paths([], ["a[", "b"])

    def test_bare_bang_rule_rejected(self) -> None:
        with self.assertRaises(GlobError):
            select_paths(["a"], ["!"])

    def test_string_paths_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("a", ["a"])  # type: ignore[arg-type]

    def test_none_paths_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["a"])  # type: ignore[arg-type]

    def test_none_rules_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], None)  # type: ignore[arg-type]

    def test_string_rules_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], "a")  # type: ignore[arg-type]

    def test_non_str_path_element_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a", ["b"]], ["*"])  # type: ignore[list-item]

    def test_none_path_element_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a", None], ["*"])  # type: ignore[list-item]

    def test_bad_rule_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], [1])  # type: ignore[list-item]

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(select_paths(["a"], ["a"]), tuple)

    def test_deterministic_across_input_orders(self) -> None:
        rules = ["**/*.py", "!gen/**"]
        first = select_paths(["z/a.py", "gen/q.py", "a.py"], rules)
        second = select_paths(["a.py", "gen/q.py", "z/a.py"], rules)
        self.assertEqual(first, second)
        self.assertEqual(first, ("a.py", "z/a.py"))


if __name__ == "__main__":
    unittest.main()
