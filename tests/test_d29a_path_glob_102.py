import unittest

from repo_ready.d29a_path_glob_102 import (
    MAX_LENGTH,
    GlobRule,
    PathGlobError,
    glob_match,
    parse_rule,
    path_glob,
    validate_path,
    validate_pattern,
)


class TestGlobMatchHappy(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(glob_match("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_match("src/*.py", "src/pkg/a.py"))

    def test_question_matches_one_character(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))

    def test_question_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_match("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(glob_match("f[ab].txt", "fb.txt"))
        self.assertFalse(glob_match("f[ab].txt", "fc.txt"))

    def test_doublestar_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))

    def test_doublestar_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/z/a.py"))

    def test_leading_doublestar(self) -> None:
        self.assertTrue(glob_match("**/a.py", "a.py"))
        self.assertTrue(glob_match("**/a.py", "p/q/a.py"))

    def test_trailing_doublestar(self) -> None:
        self.assertTrue(glob_match("src/**", "src/a/b"))
        self.assertTrue(glob_match("src/**", "src/a"))
        self.assertFalse(glob_match("src/**", "other/a"))

    def test_lone_doublestar_matches_everything(self) -> None:
        self.assertTrue(glob_match("**", "a"))
        self.assertTrue(glob_match("**", "a/b/c"))

    def test_consecutive_doublestars(self) -> None:
        self.assertTrue(glob_match("**/**/a", "x/y/a"))
        self.assertTrue(glob_match("**/**/a", "a"))

    def test_doublestar_with_star_segment(self) -> None:
        self.assertTrue(glob_match("**/*.md", "docs/deep/readme.md"))
        self.assertFalse(glob_match("**/*.md", "docs/deep/readme.txt"))

    def test_pattern_longer_than_path_fails(self) -> None:
        self.assertFalse(glob_match("a/b/c", "a/b"))

    def test_path_longer_than_pattern_fails(self) -> None:
        self.assertFalse(glob_match("a/b", "a/b/c"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(glob_match("README.md", "readme.md"))

    def test_dotfiles_match_star(self) -> None:
        self.assertTrue(glob_match("*", ".env"))

    def test_deep_path_does_not_recurse_out(self) -> None:
        deep = "/".join(["d"] * 1500)
        self.assertTrue(glob_match("**/d", deep))


class TestGlobMatchInvalid(unittest.TestCase):
    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match(["a"], "a")  # type: ignore[arg-type]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a", ["a"])  # type: ignore[arg-type]

    def test_none_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match(None, "a")  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match(b"a", "a")  # type: ignore[arg-type]

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("", "a")

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a", "")

    def test_dot_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("a", ".")


class TestValidatePath(unittest.TestCase):
    def test_accepts_plain_relative_path(self) -> None:
        self.assertEqual(validate_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("/etc/passwd")

    def test_rejects_parent_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("../secret")

    def test_rejects_embedded_parent_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/../../secret")

    def test_rejects_current_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/./a.py")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src//a.py")

    def test_rejects_trailing_slash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src/")

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("src\\a.py")

    def test_rejects_nul_character(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x00b")

    def test_rejects_newline(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\nb")

    def test_rejects_delete_character(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a\x7fb")

    def test_accepts_exact_max_length(self) -> None:
        self.assertEqual(validate_path("a" * MAX_LENGTH), "a" * MAX_LENGTH)

    def test_rejects_over_max_length(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_path("a" * (MAX_LENGTH + 1))

    def test_rejects_non_str(self) -> None:
        for bad in (1, 1.5, None, True, ("a",), ["a"], b"a"):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    validate_path(bad)


class TestValidatePattern(unittest.TestCase):
    def test_accepts_doublestar_segment(self) -> None:
        self.assertEqual(validate_pattern("a/**/b"), "a/**/b")

    def test_rejects_embedded_doublestar(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a/x**y")

    def test_rejects_doublestar_suffix_in_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a/**.py")

    def test_rejects_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("../**")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("/src/**")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern("a//b")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(PathGlobError):
            validate_pattern(7)  # type: ignore[arg-type]

    def test_rejects_bang_only_pattern_through_parse(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", negated=True))

    def test_passthrough_glob_rule(self) -> None:
        rule = GlobRule("a", negated=True)
        self.assertIs(parse_rule(rule), rule)

    def test_rejects_non_str_non_rule(self) -> None:
        for bad in (1, None, ["a"], b"a"):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    parse_rule(bad)

    def test_rejects_negated_traversal(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!../x")


class TestGlobRuleDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_default_not_negated(self) -> None:
        self.assertFalse(GlobRule("a").negated)

    def test_rejects_invalid_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule("../a")

    def test_rejects_non_bool_negated(self) -> None:
        for bad in (1, 0, "yes", None):
            with self.subTest(bad=bad):
                with self.assertRaises(PathGlobError):
                    GlobRule("a", negated=bad)  # type: ignore[arg-type]


class TestPathGlobHappy(unittest.TestCase):
    def test_single_positive_rule(self) -> None:
        self.assertEqual(path_glob(["*.py"], ["a.py", "b.txt"]), ("a.py",))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], ["a.py"]), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []), ())

    def test_negation_removes_matches(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "other/c.py"]
        self.assertEqual(
            path_glob(["src/**", "!src/gen/**"], paths),
            ("src/a.py",),
        )

    def test_later_positive_reincludes(self) -> None:
        paths = ["src/gen/b.py"]
        self.assertEqual(
            path_glob(["src/**", "!src/gen/**", "src/gen/b.py"], paths),
            ("src/gen/b.py",),
        )

    def test_negation_alone_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!a"], ["a"]), ())

    def test_order_matters_for_negation(self) -> None:
        paths = ["a"]
        self.assertEqual(path_glob(["!a", "a"], paths), ("a",))
        self.assertEqual(path_glob(["a", "!a"], paths), ())

    def test_glob_rule_objects_accepted(self) -> None:
        rules = [GlobRule("src/**"), GlobRule("src/x", negated=True)]
        self.assertEqual(path_glob(rules, ["src/a", "src/x"]), ("src/a",))

    def test_tuple_inputs_accepted(self) -> None:
        self.assertEqual(path_glob(("*.py",), ("a.py",)), ("a.py",))

    def test_output_sorted_by_code_point(self) -> None:
        paths = ["b", "B", "a/z", "a", "_"]
        self.assertEqual(path_glob(["**"], paths), ("B", "_", "a", "a/z", "b"))

    def test_output_is_deduplicated(self) -> None:
        self.assertEqual(path_glob(["*"], ["a", "a", "b", "a"]), ("a", "b"))

    def test_output_is_tuple(self) -> None:
        self.assertIsInstance(path_glob(["*"], ["a"]), tuple)

    def test_deterministic_across_input_order(self) -> None:
        paths = ["c/1", "a/2", "b/3"]
        self.assertEqual(
            path_glob(["**"], paths),
            path_glob(["**"], list(reversed(paths))),
        )

    def test_input_lists_not_mutated(self) -> None:
        rules = ["**", "!a"]
        paths = ["b", "a"]
        path_glob(rules, paths)
        self.assertEqual(rules, ["**", "!a"])
        self.assertEqual(paths, ["b", "a"])


class TestPathGlobInvalid(unittest.TestCase):
    def test_rules_must_be_sequence(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob("*.py", ["a.py"])  # type: ignore[arg-type]

    def test_paths_must_be_sequence(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], "a.py")  # type: ignore[arg-type]

    def test_rules_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(None, ["a"])  # type: ignore[arg-type]

    def test_paths_none_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], None)  # type: ignore[arg-type]

    def test_rules_set_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob({"*"}, ["a"])  # type: ignore[arg-type]

    def test_paths_set_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], {"a"})  # type: ignore[arg-type]

    def test_list_element_in_paths_rejected_without_type_error(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], [["a"]])  # type: ignore[list-item]

    def test_nested_list_in_rules_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([["*"]], ["a"])  # type: ignore[list-item]

    def test_invalid_rule_rejected_even_without_paths(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["../x"], [])

    def test_invalid_path_rejected_even_without_rules(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([], ["../x"])

    def test_traversal_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["a/../../etc/passwd"])

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["**"], ["/etc/passwd"])

    def test_empty_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob([""], ["a"])

    def test_empty_negated_rule_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["!"], ["a"])

    def test_empty_path_element_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            path_glob(["*"], [""])


if __name__ == "__main__":
    unittest.main()
