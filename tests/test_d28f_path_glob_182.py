"""Unit tests for repo_ready.d28f_path_glob_182 (variant d28f-182)."""

import dataclasses
import unittest

from repo_ready.d28f_path_glob_182 import (
    GlobError,
    GlobRule,
    compile_pattern,
    match_path,
    path_glob,
)


class TestMatchBasics(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_path("*.py", "a.py"))
        self.assertTrue(match_path("*.py", ".py") is False)  # hidden name
        self.assertFalse(match_path("*.py", "dir/a.py"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(match_path("a*b", "ab"))
        self.assertTrue(match_path("a*b", "axxb"))

    def test_question_mark_matches_exactly_one(self) -> None:
        self.assertTrue(match_path("a?c", "abc"))
        self.assertFalse(match_path("a?c", "ac"))
        self.assertFalse(match_path("a?c", "abbc"))
        self.assertFalse(match_path("a?c", "a/c"))

    def test_bracket_set_and_range(self) -> None:
        self.assertTrue(match_path("[abc].txt", "b.txt"))
        self.assertFalse(match_path("[abc].txt", "d.txt"))
        self.assertTrue(match_path("file[0-9]", "file7"))
        self.assertFalse(match_path("file[0-9]", "filex"))

    def test_bracket_negation_both_forms(self) -> None:
        self.assertTrue(match_path("[!a]x", "bx"))
        self.assertFalse(match_path("[!a]x", "ax"))
        self.assertTrue(match_path("[^a]x", "bx"))
        self.assertFalse(match_path("[^a]x", "ax"))

    def test_bracket_first_close_bracket_is_literal(self) -> None:
        self.assertTrue(match_path("[]]", "]"))
        self.assertFalse(match_path("[]]", "a"))

    def test_bracket_dash_at_end_is_literal(self) -> None:
        self.assertTrue(match_path("[a-]", "-"))
        self.assertTrue(match_path("[a-]", "a"))

    def test_backslash_escapes_metacharacters(self) -> None:
        self.assertTrue(match_path(r"a\*b", "a*b"))
        self.assertFalse(match_path(r"a\*b", "axb"))
        self.assertTrue(match_path(r"\[x]", "[x]"))
        self.assertFalse(match_path(r"\[x]", "ax]"))

    def test_consecutive_stars_behave_like_one(self) -> None:
        self.assertTrue(match_path("a**b", "a-x-b"))  # not a globstar: no "/" crossing
        self.assertFalse(match_path("a**b", "a/x/b"))
        self.assertTrue(match_path("a***b", "axb"))


class TestGlobstar(unittest.TestCase):
    def test_globstar_zero_segments(self) -> None:
        self.assertTrue(match_path("**/x.py", "x.py"))

    def test_globstar_many_segments(self) -> None:
        self.assertTrue(match_path("**/x.py", "a/b/c/x.py"))
        self.assertTrue(match_path("src/**/x.py", "src/a/b/x.py"))
        self.assertTrue(match_path("src/**/x.py", "src/x.py"))

    def test_globstar_trailing(self) -> None:
        self.assertTrue(match_path("docs/**", "docs/a/b"))
        self.assertTrue(match_path("docs/**", "docs"))
        self.assertFalse(match_path("docs/**", "other/a"))

    def test_globstar_only_whole_segment(self) -> None:
        self.assertFalse(match_path("a**/x", "a/b/x"))
        self.assertTrue(match_path("a**/x", "ab/x"))

    def test_globstar_does_not_enter_hidden_directory(self) -> None:
        self.assertFalse(match_path("**/x", ".git/x"))
        self.assertTrue(match_path(".git/**", ".git/x"))

    def test_star_does_not_match_leading_dot(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))  # a set is not a literal dot
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path(".env", ".env"))

    def test_dot_in_middle_is_ordinary(self) -> None:
        self.assertTrue(match_path("a*.py", "a.b.py"))


class TestCompileAndRules(unittest.TestCase):
    def test_compile_returns_frozen_dataclass(self) -> None:
        rule = compile_pattern("!src/**")
        self.assertIsInstance(rule, GlobRule)
        self.assertTrue(rule.negated)
        self.assertEqual(rule.text, "src/**")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = False  # type: ignore[misc]

    def test_positive_rule_not_negated(self) -> None:
        self.assertFalse(compile_pattern("src/*.py").negated)

    def test_escaped_bang_is_literal(self) -> None:
        rule = compile_pattern(r"\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(match_path(r"\!important", "!important"))

    def test_match_path_rejects_negated_pattern(self) -> None:
        with self.assertRaises(GlobError):
            match_path("!a", "a")


class TestPathGlob(unittest.TestCase):
    def test_basic_selection_sorted(self) -> None:
        got = path_glob(["**/*.py"], ["b/z.py", "a.py", "a.txt", "b/a.py"])
        self.assertEqual(got, ["a.py", "b/a.py", "b/z.py"])

    def test_negation_last_match_wins(self) -> None:
        paths = ["src/a.py", "src/gen/b.py", "tests/c.py"]
        self.assertEqual(
            path_glob(["**/*.py", "!src/gen/**"], paths),
            ["src/a.py", "tests/c.py"],
        )

    def test_reinclusion_after_negation(self) -> None:
        paths = ["src/gen/keep.py", "src/gen/drop.py"]
        self.assertEqual(
            path_glob(["**/*.py", "!src/gen/**", "src/gen/keep.py"], paths),
            ["src/gen/keep.py"],
        )

    def test_negation_order_matters(self) -> None:
        paths = ["a.py"]
        self.assertEqual(path_glob(["!a.py", "*.py"], paths), ["a.py"])
        self.assertEqual(path_glob(["*.py", "!a.py"], paths), [])

    def test_only_negations_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!*"], ["a", "b"]), [])

    def test_duplicate_paths_are_deduplicated(self) -> None:
        self.assertEqual(path_glob(["*"], ["a", "a", "b"]), ["a", "b"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(path_glob([], ["a"]), [])
        self.assertEqual(path_glob(["*"], []), [])
        self.assertEqual(path_glob((), ()), [])

    def test_tuple_inputs_accepted(self) -> None:
        self.assertEqual(path_glob(("*",), ("b", "a")), ["a", "b"])

    def test_result_is_list(self) -> None:
        self.assertIsInstance(path_glob(["*"], ["a"]), list)

    def test_deterministic_across_input_order(self) -> None:
        paths = ["c", "a", "b", "a/x", "B"]
        self.assertEqual(path_glob(["**"], paths), path_glob(["**"], list(reversed(paths))))
        self.assertEqual(path_glob(["**"], paths), ["B", "a", "a/x", "b", "c"])


class TestValidation(unittest.TestCase):
    def test_wrong_pattern_type_is_type_error(self) -> None:
        for bad in (None, 1, b"*", ["*"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                compile_pattern(bad)  # type: ignore[arg-type]

    def test_wrong_path_type_is_type_error(self) -> None:
        for bad in (None, 1, ["a"], b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                match_path("*", bad)  # type: ignore[arg-type]

    def test_bare_string_collections_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("*", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["*"], "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(None, ["a"])  # type: ignore[arg-type]

    def test_non_str_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["*", 3], ["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["*"], ["a", ["b"]])  # type: ignore[list-item]

    def test_empty_strings_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("")
        with self.assertRaises(GlobError):
            compile_pattern("!")
        with self.assertRaises(GlobError):
            match_path("*", "")

    def test_absolute_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("/etc/*")
        with self.assertRaises(GlobError):
            match_path("*", "/etc/passwd")

    def test_traversal_rejected_in_pattern(self) -> None:
        for bad in ("../x", "a/../b", "a/..", "./a", "a/."):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                compile_pattern(bad)

    def test_traversal_rejected_in_path(self) -> None:
        for bad in ("../x", "a/../b", "a/..", "./a"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                match_path("**", bad)

    def test_traversal_rejected_in_path_glob_before_matching(self) -> None:
        with self.assertRaises(GlobError):
            path_glob(["**"], ["ok", "../escape"])

    def test_empty_segments_rejected(self) -> None:
        for bad in ("a//b", "a/", "/", "a/b//"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                compile_pattern(bad)
        with self.assertRaises(GlobError):
            match_path("**", "a//b")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("a\x00b")
        with self.assertRaises(GlobError):
            match_path("*", "a\x00")

    def test_unclosed_bracket_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("[abc")
        with self.assertRaises(GlobError):
            compile_pattern("[]")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("[z-a]")

    def test_dangling_backslash_rejected(self) -> None:
        with self.assertRaises(GlobError):
            compile_pattern("abc\\")
        with self.assertRaises(GlobError):
            compile_pattern("[a\\")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestBoundaries(unittest.TestCase):
    def test_single_character_names(self) -> None:
        self.assertTrue(match_path("?", "a"))
        self.assertFalse(match_path("?", "ab"))

    def test_long_path_many_segments(self) -> None:
        path = "/".join(["d"] * 200) + "/f.txt"
        self.assertTrue(match_path("**/f.txt", path))
        self.assertFalse(match_path("**/g.txt", path))

    def test_pattern_matching_empty_string_segment_not_possible(self) -> None:
        self.assertFalse(match_path("a/*", "a"))


if __name__ == "__main__":
    unittest.main()
