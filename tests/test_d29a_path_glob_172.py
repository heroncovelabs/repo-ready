import unittest

from repo_ready.d29a_path_glob_172 import (
    MAX_PATH_LENGTH,
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
    validate_path,
    validate_pattern,
)


class TestMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_literal_is_not_prefix(self) -> None:
        self.assertFalse(match_path("src", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/*.py", "src/a.py"))
        self.assertFalse(match_path("src/*.py", "src/pkg/a.py"))

    def test_star_can_match_empty_name_part(self) -> None:
        self.assertTrue(match_path("src/a*", "src/a"))
        self.assertFalse(match_path("src/*.py", "src/.py"))  # leading dot needs explicit rule

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_path("f?o.txt", "foo.txt"))
        self.assertFalse(match_path("f?o.txt", "fo.txt"))
        self.assertFalse(match_path("f?.txt", "f/.txt"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_path("file[ab].txt", "filea.txt"))
        self.assertFalse(match_path("file[ab].txt", "filec.txt"))

    def test_negated_bracket_class(self) -> None:
        self.assertTrue(match_path("file[!ab].txt", "filec.txt"))
        self.assertFalse(match_path("file[!ab].txt", "filea.txt"))

    def test_bracket_class_does_not_cross_slash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a[/]b")
        self.assertFalse(match_path("a[.]b", "a/b"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("src/A.py", "src/a.py"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/**/a.py", "src/x/y/z/a.py"))

    def test_double_star_alone_matches_everything(self) -> None:
        self.assertTrue(match_path("**", "a"))
        self.assertTrue(match_path("**", "a/b/c"))

    def test_trailing_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_path("src/**", "src/a/b"))
        self.assertTrue(match_path("src/**", "src/a"))
        self.assertTrue(match_path("src/**", "src"))
        self.assertFalse(match_path("src/**", "srcx/a"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("**/test_*.py", "test_a.py"))
        self.assertTrue(match_path("**/test_*.py", "tests/unit/test_a.py"))
        self.assertFalse(match_path("**/test_*.py", "tests/unit/a.py"))

    def test_double_star_in_middle_requires_suffix(self) -> None:
        self.assertFalse(match_path("a/**/b", "a/x/c"))

    def test_double_star_with_backtracking(self) -> None:
        self.assertTrue(match_path("**/*.py", "a/b/c.py"))
        self.assertTrue(match_path("a/**/b/**/c", "a/b/b/c"))
        self.assertTrue(match_path("a/**/b/**/c", "a/x/b/y/z/c"))
        self.assertFalse(match_path("a/**/b/**/c", "a/x/c"))

    def test_star_star_inside_name_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a**b")
        with self.assertRaises(PathGlobError):
            match_path("src/**.py", "src/a.py")

    def test_deep_path_does_not_recurse(self) -> None:
        path = "/".join(["d"] * 2000) + "/x.py"
        self.assertLessEqual(len(path), MAX_PATH_LENGTH)
        self.assertTrue(match_path("**/x.py", path))


class TestHiddenFiles(unittest.TestCase):
    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("*/x", ".git/x"))

    def test_double_star_does_not_descend_into_hidden_dirs(self) -> None:
        self.assertFalse(match_path("**/x", ".git/x"))
        self.assertFalse(match_path("**", ".hidden"))

    def test_explicit_dot_pattern_matches_hidden(self) -> None:
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".github/**", ".github/workflows/ci.yml"))


class TestValidation(unittest.TestCase):
    def test_path_type_must_be_str(self) -> None:
        for bad in (None, b"a.py", 1, ["a.py"], ("a",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_path(bad)

    def test_pattern_type_must_be_str(self) -> None:
        for bad in (None, b"*", 0, ["*"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_pattern(bad)

    def test_match_path_checks_both_arguments_types(self) -> None:
        with self.assertRaises(TypeError):
            match_path(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_path("a", ["a"])  # type: ignore[arg-type]

    def test_empty_inputs_are_errors(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("")
        with self.assertRaises(PathGlobError):
            validate_pattern("")
        with self.assertRaises(PathGlobError):
            match_path("", "a")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")
        with self.assertRaises(PathGlobError):
            match_path("/etc/*", "/etc/passwd")

    def test_traversal_rejected_in_path(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/b/.."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_traversal_rejected_in_pattern(self) -> None:
        for bad in ("../*", "a/**/../b", "a/.."):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_pattern(bad)

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("./a")
        with self.assertRaises(PathGlobError):
            validate_pattern("a/./b")

    def test_empty_segments_rejected(self) -> None:
        for bad in ("a//b", "a/", "//a"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\\b")
        with self.assertRaises(PathGlobError):
            validate_pattern("a\\*")

    def test_control_characters_rejected(self) -> None:
        for bad in ("a\x00b", "a\nb", "a\tb", "a\x7fb"):
            with self.subTest(bad=bad), self.assertRaises(PathGlobError):
                validate_path(bad)

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("file[ab.txt")
        with self.assertRaises(PathGlobError):
            validate_pattern("file[!ab")

    def test_wildcard_in_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a/*.py")

    def test_length_boundary(self) -> None:
        ok = "a" * MAX_PATH_LENGTH
        self.assertEqual(validate_path(ok), ok)
        with self.assertRaises(PathGlobError):
            validate_path(ok + "a")

    def test_non_string_inside_rules_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a"], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            select_paths(["a"], [["*"]])  # type: ignore[list-item]

    def test_non_string_inside_paths_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(["a", 3], ["*"])
        with self.assertRaises(TypeError):
            select_paths([["a"]], ["*"])

    def test_bare_string_is_not_an_iterable_of_paths(self) -> None:
        with self.assertRaises(TypeError):
            select_paths("abc", ["*"])
        with self.assertRaises(TypeError):
            select_paths(["a"], "*")

    def test_non_iterable_arguments(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(None, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            select_paths(["a"], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rules(42)  # type: ignore[arg-type]

    def test_bytes_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            select_paths(b"a", ["*"])
        with self.assertRaises(TypeError):
            select_paths(["a"], b"*")


class TestGlobRuleAndParsing(unittest.TestCase):
    def test_parse_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", False))

    def test_parse_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", True))

    def test_bare_bang_is_empty_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_only_one_bang_is_negation(self) -> None:
        self.assertEqual(parse_rule("!!a"), GlobRule("!a", True))

    def test_parse_rule_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_dataclass_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            GlobRule(pattern=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GlobRule(pattern="a", negated="yes")  # type: ignore[arg-type]

    def test_dataclass_validates_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="../x")

    def test_dataclass_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_parse_rules_keeps_glob_rule_instances(self) -> None:
        rule = GlobRule("a/*", True)
        self.assertEqual(parse_rules(["b/**", rule]), (GlobRule("b/**"), rule))

    def test_parse_rules_accepts_empty_iterable(self) -> None:
        self.assertEqual(parse_rules([]), ())


class TestSelectPaths(unittest.TestCase):
    PATHS = ["src/b.py", "src/a.py", "docs/index.md", "src/pkg/c.py", "README.md", ".env"]

    def test_basic_selection_is_sorted(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["src/**"]), ("src/a.py", "src/b.py", "src/pkg/c.py"))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, []), ())

    def test_empty_paths_selects_nothing(self) -> None:
        self.assertEqual(select_paths([], ["**"]), ())

    def test_negation_removes_earlier_matches(self) -> None:
        self.assertEqual(
            select_paths(self.PATHS, ["**/*.py", "!src/pkg/**"]),
            ("src/a.py", "src/b.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(select_paths(["a.py"], ["!*.py", "*.py"]), ("a.py",))
        self.assertEqual(select_paths(["a.py"], ["*.py", "!*.py"]), ())

    def test_negation_without_prior_match_selects_nothing(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["!src/**"]), ())

    def test_negated_rule_instance(self) -> None:
        self.assertEqual(
            select_paths(["a.py", "b.py"], ["*.py", GlobRule("b.py", True)]),
            ("a.py",),
        )

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(select_paths(["a", "a", "a"], ["*"]), ("a",))

    def test_order_of_input_does_not_matter(self) -> None:
        forward = select_paths(self.PATHS, ["**"])
        backward = select_paths(list(reversed(self.PATHS)), ["**"])
        self.assertEqual(forward, backward)

    def test_hidden_files_need_explicit_rule(self) -> None:
        self.assertEqual(select_paths(self.PATHS, ["*"]), ("README.md",))
        self.assertEqual(select_paths(self.PATHS, [".*"]), (".env",))

    def test_invalid_path_in_input_raises(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["ok.py", "../escape.py"], ["**"])

    def test_invalid_path_raises_even_when_no_rule_matches(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths(["../escape.py"], ["other"])

    def test_invalid_rule_raises_even_when_no_path(self) -> None:
        with self.assertRaises(PathGlobError):
            select_paths([], ["../x"])

    def test_generator_input_is_accepted(self) -> None:
        gen = (p for p in ["a/1", "a/2"])
        self.assertEqual(select_paths(gen, ["a/*"]), ("a/1", "a/2"))

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(select_paths(["a"], ["a"]), tuple)


if __name__ == "__main__":
    unittest.main()
