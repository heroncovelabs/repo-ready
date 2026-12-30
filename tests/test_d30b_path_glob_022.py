import dataclasses
import unittest

from repo_ready.d30b_path_glob_022 import (
    GlobPattern,
    PathGlobError,
    glob_match,
    parse_pattern,
    path_glob,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))
        self.assertFalse(glob_match("src/a.py", "src/b.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/a.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/.py"))

    def test_question_matches_exactly_one_character(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "a/c"))

    def test_bracket_set_and_range(self) -> None:
        self.assertTrue(glob_match("file[ab].txt", "filea.txt"))
        self.assertTrue(glob_match("v[0-9].md", "v7.md"))
        self.assertFalse(glob_match("v[0-9].md", "vx.md"))

    def test_negated_bracket_set(self) -> None:
        self.assertTrue(glob_match("x[!0-9]", "xa"))
        self.assertFalse(glob_match("x[!0-9]", "x5"))
        self.assertTrue(glob_match("x[^0-9]", "xa"))
        with self.assertRaises(PathGlobError):
            glob_match("x[^0-9]", "x/")  # trailing separator is not a valid path

    def test_leading_bracket_is_literal_member(self) -> None:
        self.assertTrue(glob_match("a[]]b", "a]b"))
        self.assertFalse(glob_match("a[]]b", "ab"))

    def test_hyphen_at_edge_of_set_is_literal(self) -> None:
        self.assertTrue(glob_match("a[-]b", "a-b"))
        self.assertTrue(glob_match("a[x-]b", "a-b"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(glob_match("a.txt", "axtxt"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(glob_match("src/**/a.py", "lib/x/a.py"))

    def test_leading_and_trailing_double_star(self) -> None:
        self.assertTrue(glob_match("**/*.py", "a/b/c.py"))
        self.assertTrue(glob_match("**/*.py", "c.py"))
        self.assertTrue(glob_match("src/**", "src/a/b"))
        self.assertTrue(glob_match("src/**", "src"))

    def test_double_star_glued_to_text_acts_like_star(self) -> None:
        self.assertTrue(glob_match("src/a**", "src/abc"))
        self.assertFalse(glob_match("src/a**", "src/x/abc"))

    def test_double_star_only_pattern_matches_everything(self) -> None:
        self.assertTrue(glob_match("**", "a/b/c"))

    def test_multiple_double_stars(self) -> None:
        self.assertTrue(glob_match("**/tests/**/*.py", "tests/a.py"))
        self.assertTrue(glob_match("**/tests/**/*.py", "x/tests/y/z/a.py"))
        self.assertFalse(glob_match("**/tests/**/*.py", "x/tests/y/a.txt"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(glob_match("a/b/c", "a/b"))
        self.assertFalse(glob_match("a/b", "a/b/c"))

    def test_match_is_full_not_prefix(self) -> None:
        self.assertFalse(glob_match("src", "src/a.py"))
        self.assertFalse(glob_match("a.py", "xa.py"))

    def test_control_characters_in_path_are_rejected_not_matched(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a.py", "a.py\n")
        with self.assertRaises(PathGlobError):
            glob_match("a*", "a\nb")

    def test_glob_match_rejects_negated_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("!src/a.py", "src/a.py")

    def test_glob_match_rejects_non_string_arguments(self) -> None:
        for pattern, path in ((None, "a"), (b"a", "a"), (["a"], "a"), ("a", None), ("a", ["a"])):
            with self.subTest(pattern=pattern, path=path), self.assertRaises(PathGlobError):
                glob_match(pattern, path)


class TestParsePattern(unittest.TestCase):
    def test_plain_pattern(self) -> None:
        self.assertEqual(parse_pattern("src/**"), GlobPattern(text="src/**", negated=False))

    def test_negated_pattern(self) -> None:
        self.assertEqual(parse_pattern("!src/gen/**"), GlobPattern(text="src/gen/**", negated=True))

    def test_repeated_negation_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_pattern("!!a")

    def test_bare_negation_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_pattern("!")

    def test_non_string_is_rejected(self) -> None:
        for bad in (None, 1, b"a", ("a",)):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                parse_pattern(bad)

    def test_pattern_dataclass_is_frozen(self) -> None:
        pattern = GlobPattern(text="a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.text = "b"  # type: ignore[misc]

    def test_pattern_dataclass_validates_fields(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobPattern(text="")
        with self.assertRaises(PathGlobError):
            GlobPattern(text="a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(PathGlobError):
            GlobPattern(text=None)  # type: ignore[arg-type]

    def test_pattern_method_matches_path(self) -> None:
        self.assertTrue(GlobPattern(text="src/**/*.py").matches("src/a/b.py"))
        self.assertFalse(GlobPattern(text="src/**/*.py").matches("docs/b.py"))


class TestValidatePath(unittest.TestCase):
    def test_accepts_plain_relative_paths(self) -> None:
        self.assertEqual(validate_path("src/a.py"), "src/a.py")
        self.assertEqual(validate_path(".hidden"), ".hidden")
        self.assertEqual(validate_path("a..b"), "a..b")

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 3, b"src", ["src"], ("src",)):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")

    def test_rejects_absolute_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_rejects_traversal(self) -> None:
        for bad in ("..", "../x", "src/../x", "src/..", "a/./b"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_backslash(self) -> None:
        for bad in ("..\\x", "src\\a.py"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_empty_segments(self) -> None:
        for bad in ("a//b", "a/", "//a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_rejects_control_characters(self) -> None:
        for bad in ("a\nb", "a\x00b", "a\tb", "a\x7f"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_trailing_newline_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/a.py\n")


class TestMalformedPatterns(unittest.TestCase):
    def test_unterminated_bracket_is_rejected(self) -> None:
        for bad in ("a[bc", "a[", "src/[!x"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                glob_match(bad, "a")

    def test_empty_bracket_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a[]", "a")

    def test_reversed_range_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("[z-a]", "b")

    def test_empty_pattern_segment_is_rejected(self) -> None:
        for bad in ("src//a", "src/", "/src", ".", "src/./a", "src/../a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                GlobPattern(text=bad)

    def test_pattern_with_backslash_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobPattern(text="src\\*")


class TestPathGlob(unittest.TestCase):
    def test_empty_inputs_give_empty_result(self) -> None:
        self.assertEqual(path_glob([], []), ())
        self.assertEqual(path_glob(["**"], []), ())
        self.assertEqual(path_glob([], ["a"]), ())

    def test_empty_pattern_string_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([""], ["a"])

    def test_selects_matches_sorted_and_deduplicated(self) -> None:
        result = path_glob(["src/**/*.py"], ["src/b.py", "src/a/c.py", "src/b.py", "docs/x.md"])
        self.assertEqual(result, ("src/a/c.py", "src/b.py"))

    def test_output_is_independent_of_input_order(self) -> None:
        paths = ["z.py", "a.py", "m/n.py"]
        self.assertEqual(path_glob(["**"], paths), path_glob(["**"], list(reversed(paths))))
        self.assertEqual(path_glob(["**"], paths), ("a.py", "m/n.py", "z.py"))

    def test_accepts_set_and_frozenset_of_paths(self) -> None:
        self.assertEqual(path_glob(["*.py"], {"b.py", "a.py"}), ("a.py", "b.py"))
        self.assertEqual(path_glob(["*.py"], frozenset({"a.py"})), ("a.py",))

    def test_accepts_tuple_of_patterns(self) -> None:
        self.assertEqual(path_glob(("*.py",), ("a.py", "b.md")), ("a.py",))

    def test_negation_removes_matches(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "src/gen/x/c.py"]
        self.assertEqual(
            path_glob(["src/**", "!src/gen/**"], paths),
            ("src/a.py",),
        )

    def test_last_matching_rule_wins(self) -> None:
        paths = ["a.py"]
        self.assertEqual(path_glob(["*.py", "!a.py"], paths), ())
        self.assertEqual(path_glob(["!a.py", "*.py"], paths), ("a.py",))

    def test_negation_without_positive_rule_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!a.py"], ["a.py", "b.py"]), ())

    def test_negation_is_not_a_filter_for_unmatched_paths(self) -> None:
        self.assertEqual(path_glob(["*.py", "!gen.py"], ["a.py", "gen.py", "b.md"]), ("a.py",))

    def test_patterns_must_be_list_or_tuple(self) -> None:
        for bad in ("*.py", None, {"*.py"}, b"*.py", 3):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(bad, ["a.py"])

    def test_paths_must_be_collection(self) -> None:
        for bad in ("a.py", None, 3, b"a.py"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(["*"], bad)

    def test_pattern_records_must_be_strings(self) -> None:
        for bad in (None, 1, ["*.py"], b"*.py"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(["*.py", bad], ["a.py"])

    def test_path_records_must_be_strings(self) -> None:
        for bad in (None, 1, ["a.py"], ("a.py",), b"a.py"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                path_glob(["*.py"], ["a.py", bad])

    def test_malformed_path_record_is_rejected_even_if_no_rule_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["zzz"], ["../escape"])

    def test_malformed_pattern_record_is_rejected_even_without_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a[", "*"], [])

    def test_traversal_in_pattern_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["../*"], ["a"])

    def test_absolute_path_record_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["/etc/passwd"])

    def test_root_level_double_star_matches_everything(self) -> None:
        self.assertEqual(path_glob(["**"], ["x", "a/b"]), ("a/b", "x"))

    def test_sort_is_codepoint_order(self) -> None:
        self.assertEqual(path_glob(["*"], ["b", "B", "a"]), ("B", "a", "b"))


if __name__ == "__main__":
    unittest.main()
