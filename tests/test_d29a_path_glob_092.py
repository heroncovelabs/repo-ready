import unittest

from repo_ready.d29a_path_glob_092 import (
    GlobRule,
    PathGlobError,
    compile_rules,
    filter_paths,
    glob_match,
    normalize_path,
    parse_rule,
)


class TestNormalizePath(unittest.TestCase):
    def test_accepts_plain_relative_path(self) -> None:
        self.assertEqual(normalize_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_accepts_single_segment(self) -> None:
        self.assertEqual(normalize_path("README"), "README")

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                normalize_path(value)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("")

    def test_rejects_nul_character(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("a\x00b")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(PathGlobError):
            normalize_path("/etc/passwd")

    def test_rejects_parent_traversal(self) -> None:
        for value in ("../x", "a/../b", "a/.."):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                normalize_path(value)

    def test_rejects_dot_segment(self) -> None:
        for value in (".", "./a", "a/./b"):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                normalize_path(value)

    def test_rejects_empty_segments(self) -> None:
        for value in ("a//b", "a/", "/"):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                normalize_path(value)


class TestGlobMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))
        self.assertFalse(glob_match("src/a.py", "src/b.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/a.py"))

    def test_star_matches_empty_segment_text(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(glob_match("a?c", "abc"))
        self.assertFalse(glob_match("a?c", "ac"))
        self.assertFalse(glob_match("a?c", "abbc"))

    def test_bracket_class(self) -> None:
        self.assertTrue(glob_match("file[0-9].txt", "file7.txt"))
        self.assertFalse(glob_match("file[0-9].txt", "fileX.txt"))

    def test_negated_bracket_class(self) -> None:
        self.assertTrue(glob_match("file[!0-9].txt", "fileX.txt"))
        self.assertFalse(glob_match("file[!0-9].txt", "file1.txt"))

    def test_match_is_whole_path(self) -> None:
        self.assertFalse(glob_match("src", "src/a.py"))
        self.assertFalse(glob_match("src/a.py", "x/src/a.py"))

    def test_dot_files_are_not_special(self) -> None:
        self.assertTrue(glob_match("*", ".env"))
        self.assertTrue(glob_match("**/.env", "a/.env"))


class TestRecursiveGlob(unittest.TestCase):
    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(glob_match("src/**/a.py", "lib/x/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(glob_match("**/*.py", "a.py"))
        self.assertTrue(glob_match("**/*.py", "a/b/c.py"))
        self.assertFalse(glob_match("**/*.py", "a/b/c.txt"))

    def test_trailing_double_star(self) -> None:
        self.assertTrue(glob_match("src/**", "src/a/b"))
        self.assertFalse(glob_match("src/**", "lib/a"))

    def test_only_double_star(self) -> None:
        self.assertTrue(glob_match("**", "a/b/c"))
        self.assertTrue(glob_match("**", "a"))

    def test_consecutive_double_stars(self) -> None:
        self.assertTrue(glob_match("a/**/**/b", "a/b"))
        self.assertTrue(glob_match("a/**/**/b", "a/x/y/b"))

    def test_double_star_inside_segment_is_rejected(self) -> None:
        for pattern in ("a**b", "**.py", "src/x**"):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                glob_match(pattern, "a")

    def test_single_star_is_not_recursive(self) -> None:
        self.assertFalse(glob_match("*/a.py", "x/y/a.py"))


class TestPatternValidation(unittest.TestCase):
    def test_pattern_must_be_string(self) -> None:
        for value in (None, 1, ["a"], b"a"):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                glob_match(value, "a")

    def test_pattern_must_not_be_empty(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("", "a")

    def test_pattern_must_be_relative(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("/src/*.py", "src/a.py")

    def test_pattern_rejects_traversal(self) -> None:
        for pattern in ("../*", "src/../*", "src/./a"):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                glob_match(pattern, "a")

    def test_pattern_rejects_empty_segment(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("src//*.py", "src/a.py")

    def test_pattern_rejects_unclosed_bracket(self) -> None:
        for pattern in ("a[bc", "src/[/x", "a[!"):
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                glob_match(pattern, "a")

    def test_pattern_rejects_negation_prefix(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("!a.py", "a.py")

    def test_path_is_validated_even_for_pattern_errors(self) -> None:
        with self.assertRaises(PathGlobError):
            glob_match("*", "../a")


class TestParseRule(unittest.TestCase):
    def test_positive_rule(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule(pattern="src/**", negated=False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule(pattern="src/gen/**", negated=True))

    def test_bare_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!")

    def test_double_bang_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("!!a")

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 1, ["a"]):
            with self.subTest(value=value), self.assertRaises(PathGlobError):
                parse_rule(value)

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            parse_rule("")

    def test_rule_matches(self) -> None:
        self.assertTrue(GlobRule("*.py").matches("a.py"))
        self.assertFalse(GlobRule("*.py").matches("a.txt"))

    def test_dataclass_rejects_non_bool_negated(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]

    def test_dataclass_rejects_bad_pattern(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="../a")

    def test_dataclass_rejects_negation_in_body(self) -> None:
        with self.assertRaises(PathGlobError):
            GlobRule(pattern="!a")

    def test_dataclass_is_frozen(self) -> None:
        rule = GlobRule("a")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]


class TestCompileRules(unittest.TestCase):
    def test_compiles_strings_and_rules_in_order(self) -> None:
        rules = compile_rules(["src/**", GlobRule("a.py", negated=True)])
        self.assertEqual(rules, (GlobRule("src/**"), GlobRule("a.py", negated=True)))

    def test_accepts_tuple_and_empty_sequence(self) -> None:
        self.assertEqual(compile_rules(("a",)), (GlobRule("a"),))
        self.assertEqual(compile_rules([]), ())

    def test_bare_string_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules("src/**")

    def test_none_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules(None)

    def test_bad_item_reports_error(self) -> None:
        for item in (None, 3, ["a"], b"a"):
            with self.subTest(item=item), self.assertRaises(PathGlobError):
                compile_rules(["ok", item])

    def test_bad_string_item_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            compile_rules(["ok", "../escape"])


class TestFilterPaths(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], []), ())
        self.assertEqual(filter_paths(["*"], []), ())

    def test_no_rules_selects_nothing(self) -> None:
        self.assertEqual(filter_paths([], ["a.py"]), ())

    def test_selects_matching_paths_sorted(self) -> None:
        result = filter_paths(["**/*.py"], ["z/b.py", "a.py", "a/c.py"])
        self.assertEqual(result, ("a.py", "a/c.py", "z/b.py"))

    def test_output_is_sorted_by_code_point(self) -> None:
        result = filter_paths(["*"], ["b", "B", "a", "_"])
        self.assertEqual(result, ("B", "_", "a", "b"))

    def test_duplicates_are_removed(self) -> None:
        result = filter_paths(["*.py", "a.*"], ["a.py", "a.py", "b.py"])
        self.assertEqual(result, ("a.py", "b.py"))

    def test_negation_removes_earlier_matches(self) -> None:
        result = filter_paths(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_positive_rule_reselects(self) -> None:
        result = filter_paths(["**", "!src/**", "src/keep.py"], ["src/a.py", "src/keep.py", "x"])
        self.assertEqual(result, ("src/keep.py", "x"))

    def test_negation_before_positive_has_no_effect(self) -> None:
        result = filter_paths(["!a.py", "*.py"], ["a.py"])
        self.assertEqual(result, ("a.py",))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(["!*"], ["a", "b"]), ())

    def test_accepts_glob_rule_objects(self) -> None:
        result = filter_paths([GlobRule("*.py"), GlobRule("a.py", negated=True)], ["a.py", "b.py"])
        self.assertEqual(result, ("b.py",))

    def test_accepts_generators_for_paths(self) -> None:
        result = filter_paths(["*"], (p for p in ["b", "a"]))
        self.assertEqual(result, ("a", "b"))

    def test_rules_must_be_sequence(self) -> None:
        for rules in (None, "*.py", GlobRule("*.py")):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                filter_paths(rules, ["a"])

    def test_paths_must_be_iterable_not_string(self) -> None:
        for paths in (None, "a.py", b"a.py", 3):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                filter_paths(["*"], paths)

    def test_invalid_path_record_is_rejected_even_when_unmatched(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["*.py"], ["a.py", "../evil.py"])

    def test_non_string_path_record_is_rejected(self) -> None:
        for item in (None, 1, ["a.py"], b"a.py"):
            with self.subTest(item=item), self.assertRaises(PathGlobError):
                filter_paths(["*"], ["a", item])

    def test_empty_path_record_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["*"], [""])

    def test_absolute_path_record_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["*"], ["/etc/passwd"])

    def test_invalid_rule_in_list_is_rejected(self) -> None:
        with self.assertRaises(PathGlobError):
            filter_paths(["*", "!"], ["a"])

    def test_deterministic_across_calls(self) -> None:
        rules = ["**/*.py", "!tests/**"]
        paths = ["tests/a.py", "src/b.py", "src/c/d.py"]
        self.assertEqual(filter_paths(rules, paths), filter_paths(rules, list(reversed(paths))))

    def test_long_path_boundary(self) -> None:
        deep = "/".join(["d"] * 200) + "/x.py"
        self.assertEqual(filter_paths(["**/x.py"], [deep]), (deep,))

    def test_bracket_and_question_in_filter(self) -> None:
        result = filter_paths(["f?[0-9].txt"], ["f1.txt", "fa.txt", "f12.txt"])
        self.assertEqual(result, ("f12.txt",))


if __name__ == "__main__":
    unittest.main()
