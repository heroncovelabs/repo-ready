import dataclasses
import unittest

from repo_ready.d28f_path_glob_002 import (
    MAX_LENGTH,
    GlobError,
    GlobRule,
    compile_glob,
    path_glob,
    validate_path,
)


class TestCompile(unittest.TestCase):
    def test_returns_frozen_rule(self) -> None:
        rule = compile_glob("src/*.py")
        self.assertIsInstance(rule, GlobRule)
        self.assertEqual(rule.pattern, "src/*.py")
        self.assertFalse(rule.negated)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_negation_prefix(self) -> None:
        rule = compile_glob("!build/*")
        self.assertTrue(rule.negated)
        self.assertEqual(rule.pattern, "!build/*")

    def test_escaped_bang_is_literal(self) -> None:
        rule = compile_glob("\\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))

    def test_globstar_segment_recorded(self) -> None:
        rule = compile_glob("a/**/b")
        self.assertEqual(rule.globstars, frozenset({1}))
        self.assertEqual(len(rule.segments), 3)

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("")

    def test_bare_negation_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("!")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("/etc/*")
        with self.assertRaises(GlobError):
            compile_glob("!/etc/*")

    def test_empty_segment_rejected(self) -> None:
        for bad in ("a//b", "a/", "a/b/"):
            with self.subTest(pattern=bad):
                with self.assertRaises(GlobError):
                    compile_glob(bad)

    def test_traversal_segment_rejected(self) -> None:
        for bad in ("../x", "a/../b", "a/./b", "./x"):
            with self.subTest(pattern=bad):
                with self.assertRaises(GlobError):
                    compile_glob(bad)

    def test_unterminated_class_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("a[bc")

    def test_empty_class_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("a[]")
        with self.assertRaises(GlobError):
            compile_glob("a[!]")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("[z-a]")

    def test_slash_inside_class_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("[a/b]")

    def test_dangling_escape_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("abc\\")

    def test_wrong_type_rejected(self) -> None:
        for bad in (None, 1, b"*.py", ["*.py"], 1.5):
            with self.subTest(value=bad):
                with self.assertRaises(GlobError):
                    compile_glob(bad)

    def test_too_long_pattern_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_glob("a" * (MAX_LENGTH + 1))
        self.assertEqual(len(compile_glob("a" * MAX_LENGTH).segments), 1)


class TestMatches(unittest.TestCase):
    def assertMatch(self, pattern: str, path: str, expected: bool = True) -> None:
        self.assertIs(compile_glob(pattern).matches(path), expected, (pattern, path))

    def test_literal(self) -> None:
        self.assertMatch("README.md", "README.md")
        self.assertMatch("README.md", "readme.md", False)

    def test_star_within_segment(self) -> None:
        self.assertMatch("*.py", "main.py")
        self.assertMatch("*.py", ".py")
        self.assertMatch("*.py", "pkg/main.py", False)

    def test_star_empty_run(self) -> None:
        self.assertMatch("a*b", "ab")
        self.assertMatch("a*b", "axxb")
        self.assertMatch("a*b", "axxc", False)

    def test_question_one_char(self) -> None:
        self.assertMatch("a?c", "abc")
        self.assertMatch("a?c", "ac", False)
        self.assertMatch("a?c", "abbc", False)

    def test_question_does_not_cross_slash(self) -> None:
        self.assertMatch("a?b", "a/b", False)

    def test_class_set_and_range(self) -> None:
        self.assertMatch("file[0-9].txt", "file7.txt")
        self.assertMatch("file[0-9].txt", "filex.txt", False)
        self.assertMatch("[abc]x", "bx")
        self.assertMatch("[abc]x", "dx", False)

    def test_class_negation(self) -> None:
        self.assertMatch("[!a]x", "bx")
        self.assertMatch("[!a]x", "ax", False)
        self.assertMatch("[^a]x", "bx")

    def test_class_literal_closing_bracket_first(self) -> None:
        self.assertMatch("[]]", "]")

    def test_class_does_not_match_slash(self) -> None:
        self.assertMatch("a[!x]b", "a/b", False)

    def test_escape_metacharacters(self) -> None:
        self.assertMatch("a\\*b", "a*b")
        self.assertMatch("a\\*b", "axb", False)
        self.assertMatch("a\\?", "a?")

    def test_globstar_zero_or_more_leading(self) -> None:
        self.assertMatch("**/x.py", "x.py")
        self.assertMatch("**/x.py", "a/b/x.py")
        self.assertMatch("**/x.py", "a/b/y.py", False)

    def test_globstar_middle(self) -> None:
        self.assertMatch("a/**/b", "a/b")
        self.assertMatch("a/**/b", "a/x/y/b")
        self.assertMatch("a/**/b", "b/a/x", False)

    def test_trailing_globstar_needs_one_segment(self) -> None:
        self.assertMatch("a/**", "a/x")
        self.assertMatch("a/**", "a/x/y")
        self.assertMatch("a/**", "a", False)
        self.assertMatch("a/**", "b/x", False)

    def test_globstar_inside_segment_acts_like_star(self) -> None:
        self.assertMatch("a**b", "axyzb")
        self.assertMatch("a**b", "a/b", False)

    def test_star_does_not_match_across_segments(self) -> None:
        self.assertMatch("src/*", "src/a.py")
        self.assertMatch("src/*", "src/a/b.py", False)

    def test_segment_count_must_match(self) -> None:
        self.assertMatch("a/b", "a", False)
        self.assertMatch("a", "a/b", False)


class TestValidatePath(unittest.TestCase):
    def test_accepts_relative_path(self) -> None:
        self.assertEqual(validate_path("a/b.txt"), "a/b.txt")

    def test_rejects_wrong_types(self) -> None:
        for bad in (None, 0, False, b"a", ["a"], ("a",)):
            with self.subTest(value=bad):
                with self.assertRaises(GlobError):
                    validate_path(bad)

    def test_rejects_empty(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("")

    def test_rejects_absolute(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("/etc/passwd")

    def test_rejects_traversal(self) -> None:
        for bad in ("..", "../x", "a/../b", "a/..", "./a", "a/./b"):
            with self.subTest(path=bad):
                with self.assertRaises(GlobError):
                    validate_path(bad)

    def test_rejects_empty_segments(self) -> None:
        for bad in ("a//b", "a/", "//a"):
            with self.subTest(path=bad):
                with self.assertRaises(GlobError):
                    validate_path(bad)

    def test_rejects_nul(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a\x00b")

    def test_rejects_too_long(self) -> None:
        with self.assertRaises(GlobError):
            validate_path("a" * (MAX_LENGTH + 1))

    def test_dotfile_names_allowed(self) -> None:
        self.assertEqual(validate_path(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(validate_path("..hidden"), "..hidden")


class TestPathGlob(unittest.TestCase):
    def test_no_patterns_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], ["a.py"]), ())

    def test_no_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["*"], []), ())

    def test_empty_inputs_both(self) -> None:
        self.assertEqual(path_glob((), ()), ())

    def test_result_is_sorted_tuple(self) -> None:
        result = path_glob(["*.py"], ["c.py", "a.py", "b.py"])
        self.assertEqual(result, ("a.py", "b.py", "c.py"))
        self.assertIsInstance(result, tuple)

    def test_sorting_is_codepoint_order(self) -> None:
        result = path_glob(["*"], ["b", "B", "a", "_"])
        self.assertEqual(result, ("B", "_", "a", "b"))

    def test_duplicates_collapsed(self) -> None:
        self.assertEqual(path_glob(["*"], ["a", "a", "a"]), ("a",))

    def test_input_order_does_not_change_result(self) -> None:
        paths = ["x/1", "x/2", "y", "x/0"]
        self.assertEqual(path_glob(["x/*"], paths), path_glob(["x/*"], list(reversed(paths))))

    def test_negation_excludes_earlier_match(self) -> None:
        result = path_glob(["src/**", "!src/gen/**"], ["src/a.py", "src/gen/b.py", "docs/c.md"])
        self.assertEqual(result, ("src/a.py",))

    def test_later_positive_rule_reincludes(self) -> None:
        result = path_glob(["*.md", "!*", "README.md"], ["README.md", "a.md", "x.py"])
        self.assertEqual(result, ("README.md",))

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!*.py"], ["a.py", "b.md"]), ())

    def test_negation_before_positive_has_no_effect(self) -> None:
        self.assertEqual(path_glob(["!a", "*"], ["a", "b"]), ("a", "b"))

    def test_invalid_pattern_rejected_even_if_no_paths(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["a/../b"], [])

    def test_invalid_path_rejected_even_if_no_pattern_matches(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*.txt"], ["ok.py", "../escape.txt"])

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*"], ["/etc/passwd"])

    def test_non_list_patterns_rejected(self) -> None:
        for bad in ("*.py", None, {"*.py"}, 3):
            with self.subTest(value=bad):
                with self.assertRaises(GlobError):
                    path_glob(bad, ["a.py"])

    def test_non_list_paths_rejected(self) -> None:
        for bad in ("a.py", None, {"a.py"}, 3):
            with self.subTest(value=bad):
                with self.assertRaises(GlobError):
                    path_glob(["*.py"], bad)

    def test_non_string_record_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*.py"], ["a.py", ["nested"]])
        with self.assertRaises(GlobError):
            path_glob(["*.py", None], ["a.py"])

    def test_non_string_record_with_unhashable_type_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob([{"k": "v"}], ["a.py"])

    def test_bool_and_int_records_rejected(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["*"], [True])
        with self.assertRaises(GlobError):
            path_glob(["*"], [10**30])

    def test_str_subclass_rejected(self) -> None:
        class Sneaky(str):
            pass

        with self.assertRaises(GlobError):
            path_glob([Sneaky("*")], ["a"])

    def test_deterministic_repeat_runs(self) -> None:
        patterns = ["**/*.py", "!tests/**"]
        paths = ["pkg/a.py", "tests/t.py", "pkg/sub/b.py", "README.md"]
        first = path_glob(patterns, paths)
        for _ in range(3):
            self.assertEqual(path_glob(patterns, paths), first)
        self.assertEqual(first, ("pkg/a.py", "pkg/sub/b.py"))

    def test_deep_globstar_path(self) -> None:
        deep = "/".join(["d"] * 200) + "/f.py"
        self.assertEqual(path_glob(["**/f.py"], [deep]), (deep,))


if __name__ == "__main__":
    unittest.main()
