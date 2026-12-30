import unittest

from repo_ready.d30b_path_glob_002 import (
    GlobRule,
    PathGlobError,
    glob_match,
    parse_rule,
    path_glob,
)

FILES = (
    "README.md",
    "setup.py",
    "src/app.py",
    "src/pkg/__init__.py",
    "src/pkg/core.py",
    "src/pkg/sub/deep.py",
    "tests/test_app.py",
    ".hidden",
    "src/.secret.py",
    "docs/.cache/x.md",
)


class TestGlobMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/app.py", "src/app.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(glob_match("src/app.py", "src/apps.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/app.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_match("*.py", "src/app.py"))

    def test_question_matches_exactly_one_char(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "abbc"))

    def test_bracket_set_and_range(self) -> None:
        self.assertTrue(glob_match("file[0-9].txt", "file7.txt"))
        self.assertFalse(glob_match("file[0-9].txt", "fileX.txt"))
        self.assertTrue(glob_match("[abc]x", "bx"))

    def test_negated_bracket_with_bang_and_caret(self) -> None:
        self.assertFalse(glob_match("[!a]x", "ax"))
        self.assertTrue(glob_match("[!a]x", "bx"))
        self.assertFalse(glob_match("[^a]x", "ax"))
        self.assertTrue(glob_match("[^a]x", "bx"))

    def test_bracket_with_leading_close_bracket_is_literal(self) -> None:
        self.assertTrue(glob_match("[]]", "]"))
        self.assertFalse(glob_match("[]]", "a"))

    def test_backslash_quotes_metacharacters(self) -> None:
        self.assertTrue(glob_match(r"a\*b", "a*b"))
        self.assertFalse(glob_match(r"a\*b", "axb"))
        self.assertTrue(glob_match(r"a\[b", "a[b"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(glob_match("a+b(c).txt", "aab(c)txt"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/app.py", "src/app.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/deep.py", "src/pkg/sub/deep.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(glob_match("**/core.py", "src/pkg/core.py"))
        self.assertFalse(glob_match("**/core.py", "src/pkg/other.py"))

    def test_trailing_double_star_matches_subtree_and_root(self) -> None:
        self.assertTrue(glob_match("src/**", "src/pkg/core.py"))
        self.assertTrue(glob_match("src/**", "src"))

    def test_lone_double_star_matches_everything_visible(self) -> None:
        self.assertTrue(glob_match("**", "a/b/c.txt"))

    def test_double_star_inside_segment_is_plain_star(self) -> None:
        self.assertFalse(glob_match("a**", "a/b"))
        self.assertTrue(glob_match("a**", "abc"))


class TestDotfileRules(unittest.TestCase):
    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(glob_match("*", ".hidden"))
        self.assertFalse(glob_match("?hidden", ".hidden"))

    def test_bracket_does_not_match_leading_dot(self) -> None:
        self.assertFalse(glob_match("[!x]hidden", ".hidden"))

    def test_literal_dot_pattern_matches_dotfile(self) -> None:
        self.assertTrue(glob_match(".hidden", ".hidden"))
        self.assertTrue(glob_match(".*", ".hidden"))

    def test_double_star_does_not_descend_into_dot_dirs(self) -> None:
        self.assertFalse(glob_match("docs/**/x.md", "docs/.cache/x.md"))
        self.assertTrue(glob_match("docs/**/x.md", "docs/x.md"))

    def test_dot_in_middle_of_name_is_ordinary(self) -> None:
        self.assertTrue(glob_match("*.py", "app.py"))


class TestParseRule(unittest.TestCase):
    def test_plain_pattern_is_positive(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_bang_prefix_negates(self) -> None:
        self.assertEqual(parse_rule("!src/**/*.tmp"), GlobRule("src/**/*.tmp", True))

    def test_double_bang_keeps_inner_bang_as_bracket_negation_only(self) -> None:
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", True))

    def test_bang_alone_is_empty_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_parse_rule_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(b"src/*")  # type: ignore[arg-type]

    def test_glob_rule_dataclass_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_glob_rule_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(["a"])  # type: ignore[arg-type]

    def test_glob_rule_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule("a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_glob_rule_validates_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("")


class TestPathGlobSelection(unittest.TestCase):
    def test_empty_paths_gives_empty_tuple(self) -> None:
        self.assertEqual(path_glob([], ["**"]), ())

    def test_empty_rules_gives_empty_tuple(self) -> None:
        self.assertEqual(path_glob(FILES, []), ())

    def test_no_match_gives_empty_tuple(self) -> None:
        self.assertEqual(path_glob(FILES, ["nothing/*"]), ())

    def test_simple_selection(self) -> None:
        self.assertEqual(path_glob(FILES, ["src/*.py"]), ("src/app.py",))

    def test_recursive_selection(self) -> None:
        self.assertEqual(
            path_glob(FILES, ["src/**/*.py"]),
            ("src/app.py", "src/pkg/__init__.py", "src/pkg/core.py", "src/pkg/sub/deep.py"),
        )

    def test_negation_excludes_later_match(self) -> None:
        result = path_glob(FILES, ["src/**", "!src/pkg/**"])
        self.assertEqual(result, ("src/app.py",))

    def test_last_matching_rule_wins(self) -> None:
        result = path_glob(["a.py"], ["!a.py", "*.py"])
        self.assertEqual(result, ("a.py",))
        result = path_glob(["a.py"], ["*.py", "!a.py"])
        self.assertEqual(result, ())

    def test_negation_without_prior_include_keeps_nothing(self) -> None:
        self.assertEqual(path_glob(FILES, ["!src/**"]), ())

    def test_accepts_glob_rule_objects(self) -> None:
        result = path_glob(FILES, [GlobRule("src/**"), GlobRule("src/pkg/**", True)])
        self.assertEqual(result, ("src/app.py",))

    def test_mixed_str_and_rule_objects(self) -> None:
        result = path_glob(FILES, ["src/**", GlobRule("src/pkg/**", negated=True)])
        self.assertEqual(result, ("src/app.py",))

    def test_accepts_generators(self) -> None:
        result = path_glob((p for p in FILES), (r for r in ["*.md"]))
        self.assertEqual(result, ("README.md",))

    def test_dotfiles_excluded_by_wildcards(self) -> None:
        self.assertEqual(path_glob(FILES, ["*"]), ("README.md", "setup.py"))


class TestDeterministicOrdering(unittest.TestCase):
    def test_output_is_sorted(self) -> None:
        result = path_glob(["c.txt", "a.txt", "b.txt"], ["*.txt"])
        self.assertEqual(result, ("a.txt", "b.txt", "c.txt"))

    def test_output_is_independent_of_input_order(self) -> None:
        forward = path_glob(FILES, ["**"])
        backward = path_glob(list(reversed(FILES)), ["**"])
        self.assertEqual(forward, backward)

    def test_duplicates_are_removed(self) -> None:
        result = path_glob(["a.py", "a.py", "b.py"], ["*.py", "a.*"])
        self.assertEqual(result, ("a.py", "b.py"))

    def test_output_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(FILES, ["*"]), tuple)

    def test_uppercase_sorts_before_lowercase(self) -> None:
        self.assertEqual(path_glob(["b", "A", "a"], ["*"]), ("A", "a", "b"))


class TestTraversalRejection(unittest.TestCase):
    def test_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["../etc/passwd"], ["**"])

    def test_embedded_parent_segment_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["src/../../x"], ["**"])

    def test_parent_segment_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a"], ["../a"])

    def test_glob_match_rejects_traversal_in_path(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("**", "a/../b")

    def test_glob_match_rejects_traversal_in_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a/..", "a")

    def test_parent_inside_segment_is_ordinary_name(self) -> None:
        self.assertTrue(glob_match("a..b", "a..b"))

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["/etc/passwd"], ["**"])

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("/etc/*", "etc/x")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["./a.py"], ["**"])


class TestMalformedInput(unittest.TestCase):
    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([""], ["**"])

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a"], [""])

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a//b"], ["**"])

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a/"], ["**"])

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["a\x00b"], ["**"])

    def test_nul_in_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a\x00", "a")

    def test_unterminated_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a[bc", "ab")

    def test_unterminated_bracket_with_only_negation_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a[!", "ab")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("[z-a]", "b")

    def test_trailing_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a\\", "a")

    def test_trailing_backslash_inside_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("[a\\", "a")

    def test_malformed_pattern_rejected_even_when_no_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([], ["[abc"])

    def test_malformed_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestTypeValidation(unittest.TestCase):
    def test_single_string_as_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("a.py", ["*"])

    def test_bytes_as_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(b"a.py", ["*"])

    def test_single_string_as_rules_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a.py"], "*.py")

    def test_non_iterable_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(None, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(3, ["*"])  # type: ignore[arg-type]

    def test_non_iterable_rules_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a"], 5)  # type: ignore[arg-type]

    def test_non_str_path_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a", ["b"]], ["*"])  # type: ignore[list-item]

    def test_list_inside_paths_is_not_hashed(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([["a"]], ["*"])  # type: ignore[list-item]

    def test_non_str_rule_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["a"], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["a"], [("*",)])  # type: ignore[list-item]

    def test_bytes_path_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([b"a"], ["*"])  # type: ignore[list-item]

    def test_glob_match_rejects_non_str_arguments(self) -> None:
        with self.assertRaises(TypeError):
            glob_match(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            glob_match("a", ["a"])  # type: ignore[arg-type]

    def test_bool_is_not_a_valid_path(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([True], ["*"])  # type: ignore[list-item]

    def test_empty_list_of_wrong_type_is_still_checked(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([], 0)  # type: ignore[arg-type]


class TestBoundaryValues(unittest.TestCase):
    def test_single_character_path(self) -> None:
        self.assertEqual(path_glob(["a"], ["?"]), ("a",))

    def test_very_long_segment_matches(self) -> None:
        name = "x" * 5000
        self.assertTrue(glob_match("*", name))

    def test_deep_path_matches_double_star(self) -> None:
        deep = "/".join(["d"] * 2000) + "/f.txt"
        self.assertTrue(glob_match("**/f.txt", deep))

    def test_unicode_names(self) -> None:
        self.assertTrue(glob_match("données/*.md", "données/résumé.md"))

    def test_newline_is_not_a_terminator(self) -> None:
        self.assertFalse(glob_match("a", "a\n"))
        self.assertFalse(path_glob(["a\n"], ["a"]))


if __name__ == "__main__":
    unittest.main()
