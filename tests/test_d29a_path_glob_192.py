import unittest

from repo_ready.d29a_path_glob_192 import (
    GlobError,
    GlobRule,
    glob_match,
    match_paths,
    parse_rule,
    sort_paths,
)


class TestGlobMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/app.py", "src/app.py"))
        self.assertFalse(glob_match("src/app.py", "src/app.pyc"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/app.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/app.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(glob_match("a*b", "ab"))
        self.assertTrue(glob_match("a*b", "axxxb"))

    def test_question_matches_exactly_one_character(self) -> None:
        self.assertTrue(glob_match("file?.txt", "file1.txt"))
        self.assertFalse(glob_match("file?.txt", "file.txt"))
        self.assertFalse(glob_match("file?.txt", "file12.txt"))

    def test_bracket_set_and_range(self) -> None:
        self.assertTrue(glob_match("v[0-9].md", "v7.md"))
        self.assertFalse(glob_match("v[0-9].md", "va.md"))
        self.assertTrue(glob_match("v[ab].md", "vb.md"))

    def test_bracket_negation_with_bang_and_caret(self) -> None:
        self.assertTrue(glob_match("x[!0-9]", "xa"))
        self.assertFalse(glob_match("x[!0-9]", "x3"))
        self.assertTrue(glob_match("x[^0-9]", "xa"))
        self.assertFalse(glob_match("x[^0-9]", "x3"))

    def test_bracket_with_leading_closing_bracket_is_literal(self) -> None:
        self.assertTrue(glob_match("a[]]", "a]"))
        self.assertFalse(glob_match("a[]]", "ab"))

    def test_bracket_with_trailing_dash_is_literal(self) -> None:
        self.assertTrue(glob_match("a[x-]", "a-"))
        self.assertTrue(glob_match("a[x-]", "ax"))
        self.assertFalse(glob_match("a[x-]", "ay"))

    def test_backslash_escapes_metacharacters(self) -> None:
        self.assertTrue(glob_match(r"a\*b", "a*b"))
        self.assertFalse(glob_match(r"a\*b", "axb"))
        self.assertTrue(glob_match(r"a\?", "a?"))
        self.assertTrue(glob_match(r"\[x", "[x"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a.b+c(d)", "a.b+c(d)"))
        self.assertFalse(glob_match("a.b", "axb"))

    def test_consecutive_stars_behave_like_one(self) -> None:
        self.assertTrue(glob_match("a**b.py", "axyb.py"))
        self.assertFalse(glob_match("a**b.py", "a/b.py"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/app.py", "src/app.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/app.py", "src/a/b/c/app.py"))
        self.assertFalse(glob_match("src/**/app.py", "lib/a/app.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(glob_match("**/*.md", "README.md"))
        self.assertTrue(glob_match("**/*.md", "docs/guide/intro.md"))
        self.assertFalse(glob_match("**/*.md", "docs/guide/intro.txt"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(glob_match("docs/**", "docs/a"))
        self.assertTrue(glob_match("docs/**", "docs/a/b/c"))
        self.assertTrue(glob_match("docs/**", "docs"))  # zero segments

    def test_lone_double_star_matches_any_path(self) -> None:
        self.assertTrue(glob_match("**", "a"))
        self.assertTrue(glob_match("**", "a/b/c"))

    def test_double_star_inside_segment_is_plain_star(self) -> None:
        self.assertFalse(glob_match("a**", "a/b"))
        self.assertTrue(glob_match("a**", "abc"))

    def test_many_double_stars_do_not_blow_up(self) -> None:
        pattern = "/".join(["**"] * 30) + "/x.py"
        self.assertTrue(glob_match(pattern, "a/b/c/x.py"))
        self.assertFalse(glob_match(pattern, "a/b/c/y.py"))


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule(pattern="src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule(pattern="src/gen/**", negated=True))

    def test_rule_matches_helper(self) -> None:
        self.assertTrue(parse_rule("*.py").matches("a.py"))
        self.assertFalse(parse_rule("*.py").matches("a/b.py"))

    def test_bang_only_is_error(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("!")

    def test_empty_rule_is_error(self) -> None:
        with self.assertRaises(GlobError):
            parse_rule("")

    def test_non_string_rule_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)
        with self.assertRaises(TypeError):
            parse_rule(b"*.py")

    def test_glob_rule_rejects_bad_fields(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule(pattern=None)  # type: ignore[arg-type]
        with self.assertRaises(GlobError):
            GlobRule(pattern="")
        with self.assertRaises(GlobError):
            GlobRule(pattern="a/[b")

    def test_glob_rule_is_frozen(self) -> None:
        rule = GlobRule(pattern="a")
        with self.assertRaises(Exception):
            rule.pattern = "b"  # type: ignore[misc]


class TestMalformedPatterns(unittest.TestCase):
    def test_unterminated_bracket(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("a[bc", "abc")

    def test_unterminated_bracket_with_only_negation(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("a[!", "a!")

    def test_invalid_reversed_range(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("[z-a]", "b")

    def test_dangling_escape(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("abc\\", "abc")

    def test_dangling_escape_inside_class(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("[a\\", "a")

    def test_pattern_traversal_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("../secret", "secret")
        with self.assertRaises(GlobError):
            glob_match("src/../x", "src/x")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("/etc/*", "etc/passwd")

    def test_empty_segments_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("a//b", "a/b")
        with self.assertRaises(GlobError):
            glob_match("a/", "a/")

    def test_dot_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("./a", "a")

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("", "a")

    def test_nul_in_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("a\x00", "a")

    def test_non_string_pattern_is_type_error(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                glob_match(bad, "a")  # type: ignore[arg-type]


class TestInvalidPaths(unittest.TestCase):
    def test_traversal_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("*", "../etc")
        with self.assertRaises(GlobError):
            glob_match("**", "a/../../b")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("**", "/etc/passwd")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("**", "")

    def test_empty_segment_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("**", "a//b")
        with self.assertRaises(GlobError):
            glob_match("**", "a/")

    def test_dot_segment_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("**", "./a")

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("*", "a\x00b")

    def test_non_string_path_is_type_error(self) -> None:
        for bad in (None, 3, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                glob_match("*", bad)  # type: ignore[arg-type]

    def test_dotdot_inside_name_is_fine(self) -> None:
        self.assertTrue(glob_match("*", "a..b"))


class TestMatchPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/readme.md", "src/gen/x.py", "README.md"]

    def test_positive_rules_return_sorted_matches(self) -> None:
        self.assertEqual(
            match_paths(["src/**"], self.PATHS),
            ("src/a.py", "src/b.py", "src/gen/x.py"),
        )

    def test_negation_removes_earlier_matches(self) -> None:
        self.assertEqual(
            match_paths(["src/**", "!src/gen/**"], self.PATHS),
            ("src/a.py", "src/b.py"),
        )

    def test_last_matching_rule_wins_so_reinclusion_works(self) -> None:
        self.assertEqual(
            match_paths(["src/**", "!src/**", "src/a.py"], self.PATHS),
            ("src/a.py",),
        )

    def test_rule_order_matters(self) -> None:
        self.assertEqual(match_paths(["!src/**", "src/**"], self.PATHS), tuple(sorted(
            p for p in self.PATHS if p.startswith("src/")
        )))

    def test_negation_only_keeps_nothing(self) -> None:
        self.assertEqual(match_paths(["!**"], self.PATHS), ())

    def test_no_patterns_keeps_nothing(self) -> None:
        self.assertEqual(match_paths([], self.PATHS), ())

    def test_no_paths_returns_empty(self) -> None:
        self.assertEqual(match_paths(["**"], []), ())

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(match_paths(["*.py", "src/*.py"], ["a.py", "a.py"]), ("a.py",))

    def test_accepts_parsed_rules(self) -> None:
        rules = [parse_rule("src/**"), GlobRule(pattern="src/gen/**", negated=True)]
        self.assertEqual(match_paths(rules, self.PATHS), ("src/a.py", "src/b.py"))

    def test_result_is_tuple_of_str(self) -> None:
        result = match_paths(["**"], ["b", "a"])
        self.assertIsInstance(result, tuple)
        self.assertEqual(result, ("a", "b"))

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        forward = match_paths(["**"], self.PATHS)
        backward = match_paths(["**"], list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward, tuple(sorted(self.PATHS)))

    def test_generator_inputs_are_accepted(self) -> None:
        self.assertEqual(
            match_paths((r for r in ["src/**"]), (p for p in self.PATHS)),
            ("src/a.py", "src/b.py", "src/gen/x.py"),
        )

    def test_invalid_pattern_in_list_raises(self) -> None:
        with self.assertRaises(GlobError):
            match_paths(["src/**", "!"], self.PATHS)

    def test_invalid_path_raises_even_if_it_cannot_match(self) -> None:
        with self.assertRaises(GlobError):
            match_paths(["nomatch/*"], ["src/a.py", "../escape"])

    def test_invalid_pattern_raises_even_with_no_paths(self) -> None:
        with self.assertRaises(GlobError):
            match_paths(["a[", "!"], [])

    def test_bad_record_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            match_paths(["*"], [["a"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            match_paths(["*"], [1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            match_paths([None], ["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            match_paths([b"*"], ["a"])  # type: ignore[list-item]

    def test_plain_string_iterables_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_paths("src/**", self.PATHS)
        with self.assertRaises(TypeError):
            match_paths(["**"], "a.py")
        with self.assertRaises(TypeError):
            match_paths(["**"], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_paths(None, ["a"])  # type: ignore[arg-type]

    def test_unhashable_path_record_is_type_error_not_set_error(self) -> None:
        with self.assertRaises(TypeError):
            match_paths(["**"], [["nested", "list"]])  # type: ignore[list-item]


class TestSortPaths(unittest.TestCase):
    def test_sorts_and_dedupes(self) -> None:
        self.assertEqual(sort_paths(["b", "a", "b"]), ("a", "b"))

    def test_code_point_order(self) -> None:
        self.assertEqual(sort_paths(["b", "B", "a"]), ("B", "a", "b"))

    def test_empty_input(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_invalid_entries_raise(self) -> None:
        with self.assertRaises(GlobError):
            sort_paths(["a", "../b"])
        with self.assertRaises(TypeError):
            sort_paths(["a", ["b"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            sort_paths("ab")


if __name__ == "__main__":
    unittest.main()
