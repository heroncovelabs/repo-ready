import dataclasses
import unittest

from repo_ready.d30a_path_glob_062 import (
    GlobResult,
    GlobRule,
    GlobSyntaxError,
    match_pattern,
    parse_rule,
    path_glob,
)

FILES = [
    "README.md",
    "src/app.py",
    "src/pkg/__init__.py",
    "src/pkg/core/util.py",
    "src/pkg/core/util.pyc",
    "tests/test_app.py",
    "docs/a.md",
    "docs/b/c.md",
    ".hidden/x.py",
    "src/.cache.py",
]


class TestMatchPattern(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_pattern("src/app.py", "src/app.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_pattern("src/app.py", "src/app.pyc"))

    def test_star_within_segment(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/app.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/app.py"))

    def test_star_matches_empty(self) -> None:
        self.assertTrue(match_pattern("a*b", "ab"))

    def test_question_mark_one_char(self) -> None:
        self.assertTrue(match_pattern("a?c", "abc"))
        self.assertFalse(match_pattern("a?c", "ac"))
        self.assertFalse(match_pattern("a?c", "a/c"))

    def test_bracket_set(self) -> None:
        self.assertTrue(match_pattern("[ab].md", "a.md"))
        self.assertFalse(match_pattern("[ab].md", "c.md"))

    def test_bracket_range(self) -> None:
        self.assertTrue(match_pattern("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_pattern("file[0-9].txt", "fileX.txt"))

    def test_bracket_negation_bang_and_caret(self) -> None:
        self.assertTrue(match_pattern("[!a]x", "bx"))
        self.assertFalse(match_pattern("[!a]x", "ax"))
        self.assertTrue(match_pattern("[^a]x", "bx"))
        self.assertFalse(match_pattern("[^a]x", "ax"))

    def test_bracket_literal_close_first(self) -> None:
        self.assertTrue(match_pattern("[]]", "]"))

    def test_bracket_star_is_literal_inside_set(self) -> None:
        self.assertTrue(match_pattern("[*]", "*"))
        self.assertFalse(match_pattern("[*]", "a"))

    def test_escape_makes_metachar_literal(self) -> None:
        self.assertTrue(match_pattern(r"a\*b", "a*b"))
        self.assertFalse(match_pattern(r"a\*b", "aXb"))
        self.assertTrue(match_pattern(r"\?", "?"))

    def test_recursive_zero_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/app.py", "src/app.py"))

    def test_recursive_many_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/util.py", "src/pkg/core/util.py"))

    def test_recursive_leading_and_trailing(self) -> None:
        self.assertTrue(match_pattern("**/util.py", "src/pkg/core/util.py"))
        self.assertTrue(match_pattern("src/**", "src/pkg/core/util.py"))

    def test_recursive_alone_matches_any_path(self) -> None:
        self.assertTrue(match_pattern("**", "a/b/c"))

    def test_recursive_does_not_match_other_prefix(self) -> None:
        self.assertFalse(match_pattern("src/**/util.py", "docs/util.py"))

    def test_leading_dot_not_matched_by_star(self) -> None:
        self.assertFalse(match_pattern("*.py", ".hidden"))
        self.assertFalse(match_pattern("*/x.py", ".hidden/x.py"))

    def test_leading_dot_not_matched_by_recursive(self) -> None:
        self.assertFalse(match_pattern("**/x.py", ".hidden/x.py"))

    def test_explicit_leading_dot_matches(self) -> None:
        self.assertTrue(match_pattern(".*/x.py", ".hidden/x.py"))
        self.assertTrue(match_pattern(".hidden/*.py", ".hidden/x.py"))

    def test_dot_inside_name_is_ordinary(self) -> None:
        self.assertTrue(match_pattern("*.py", "src.py"))

    def test_star_then_recursive_pattern_boundary(self) -> None:
        self.assertTrue(match_pattern("src/*/util.py", "src/pkg/util.py"))
        self.assertFalse(match_pattern("src/*/util.py", "src/pkg/core/util.py"))

    def test_match_pattern_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            match_pattern(None, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_pattern("a", b"a")  # type: ignore[arg-type]

    def test_match_pattern_rejects_empty_path(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            match_pattern("a", "")


class TestParseRule(unittest.TestCase):
    def test_plain_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", False))

    def test_negated_rule(self) -> None:
        self.assertEqual(parse_rule("!src/gen/*"), GlobRule("src/gen/*", True))

    def test_escaped_bang_is_literal(self) -> None:
        self.assertEqual(parse_rule(r"\!important"), GlobRule(r"\!important", False))

    def test_rule_is_frozen_dataclass(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "b"  # type: ignore[misc]

    def test_bang_only_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("!")

    def test_empty_rule_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("")

    def test_non_string_rule_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rule(["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_rule(None)  # type: ignore[arg-type]

    def test_nul_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("a\x00b")


class TestSyntaxRejection(unittest.TestCase):
    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("/etc/*")

    def test_parent_segment_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("src/../*")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("./src/*")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("src//*.py")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("src/")

    def test_recursive_not_whole_segment_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("src/**.py")
        with self.assertRaises(GlobSyntaxError):
            parse_rule("src/a**")

    def test_unterminated_bracket_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("src/[abc")

    def test_reversed_range_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("[z-a]")

    def test_trailing_escape_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            parse_rule("abc\\")

    def test_path_traversal_in_path_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob(["**"], ["../etc/passwd"])
        with self.assertRaises(GlobSyntaxError):
            path_glob(["**"], ["a/../b"])

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob(["**"], ["/abs/file"])

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob(["**"], [""])


class TestPathGlobHappyPaths(unittest.TestCase):
    def test_single_star_rule(self) -> None:
        result = path_glob(["src/*.py"], FILES)
        self.assertEqual(result.matches, ("src/app.py",))

    def test_recursive_rule(self) -> None:
        result = path_glob(["src/**/*.py"], FILES)
        self.assertEqual(
            result.matches,
            ("src/app.py", "src/pkg/__init__.py", "src/pkg/core/util.py"),
        )

    def test_multiple_positive_rules_union(self) -> None:
        result = path_glob(["*.md", "docs/**"], FILES)
        self.assertEqual(result.matches, ("README.md", "docs/a.md", "docs/b/c.md"))

    def test_negation_removes_matches(self) -> None:
        result = path_glob(["src/**", "!src/pkg/**"], FILES)
        self.assertEqual(result.matches, ("src/app.py",))

    def test_later_positive_rule_reincludes(self) -> None:
        result = path_glob(["src/**", "!src/pkg/**", "src/pkg/core/*.py"], FILES)
        self.assertEqual(
            result.matches, ("src/app.py", "src/pkg/core/util.py")
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["!*.md"], FILES).matches, ())

    def test_rule_order_matters(self) -> None:
        a = path_glob(["!*.md", "*.md"], FILES)
        b = path_glob(["*.md", "!*.md"], FILES)
        self.assertEqual(a.matches, ("README.md",))
        self.assertEqual(b.matches, ())

    def test_result_type(self) -> None:
        result = path_glob(["*.md"], FILES)
        self.assertIsInstance(result, GlobResult)
        self.assertIsInstance(result.matches, tuple)
        self.assertEqual(len(result), 1)


class TestPathGlobDeterminism(unittest.TestCase):
    def test_output_sorted_regardless_of_input_order(self) -> None:
        forward = path_glob(["**"], FILES)
        backward = path_glob(["**"], list(reversed(FILES)))
        self.assertEqual(forward, backward)
        visible = sorted(f for f in FILES if not any(p.startswith(".") for p in f.split("/")))
        self.assertEqual(forward.matches, tuple(visible))

    def test_duplicates_reported_once(self) -> None:
        result = path_glob(["*.md", "README.md"], ["README.md", "README.md"])
        self.assertEqual(result.matches, ("README.md",))

    def test_tuple_and_list_inputs_equivalent(self) -> None:
        self.assertEqual(
            path_glob(("src/**",), tuple(FILES)),
            path_glob(["src/**"], list(FILES)),
        )

    def test_repeated_calls_identical(self) -> None:
        self.assertEqual(path_glob(["**/*.py"], FILES), path_glob(["**/*.py"], FILES))


class TestBoundaries(unittest.TestCase):
    def test_empty_rules_selects_nothing(self) -> None:
        self.assertEqual(path_glob([], FILES).matches, ())

    def test_empty_paths_selects_nothing(self) -> None:
        self.assertEqual(path_glob(["**"], []).matches, ())

    def test_both_empty(self) -> None:
        self.assertEqual(path_glob((), ()), GlobResult(matches=()))
        self.assertEqual(len(path_glob((), ())), 0)

    def test_single_char_path(self) -> None:
        self.assertEqual(path_glob(["?"], ["a"]).matches, ("a",))

    def test_long_path_segment(self) -> None:
        name = "a" * 5000
        self.assertTrue(match_pattern("*", name))
        self.assertTrue(match_pattern("a*a", name))
        self.assertFalse(match_pattern("*b", name))

    def test_many_recursive_segments(self) -> None:
        deep = "/".join(["d"] * 200) + "/x.py"
        self.assertTrue(match_pattern("**/x.py", deep))

    def test_multiple_stars_in_one_segment(self) -> None:
        self.assertTrue(match_pattern("a*b*c", "aXbYYc"))
        self.assertFalse(match_pattern("a*b*c", "aXbYY"))


class TestInputValidation(unittest.TestCase):
    def test_rules_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            path_glob("**", FILES)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(None, FILES)  # type: ignore[arg-type]

    def test_paths_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], "src/a.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(["**"], None)  # type: ignore[arg-type]

    def test_rule_element_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([["**"]], FILES)  # type: ignore[list-item]

    def test_path_element_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], [["a.py"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["**"], [b"a.py"])  # type: ignore[list-item]

    def test_unhashable_path_element_is_type_error_not_crash(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], [{"a": 1}])  # type: ignore[list-item]

    def test_non_str_numeric_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([1], FILES)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["**"], [1.5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            path_glob(["**"], [True])  # type: ignore[list-item]

    def test_none_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            path_glob(["**"], [None])  # type: ignore[list-item]

    def test_invalid_rule_fails_before_any_matching(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob(["*.py", "src/["], FILES)

    def test_invalid_path_anywhere_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob(["*"], ["ok.txt", "../escape"])

    def test_empty_string_rule_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob([""], FILES)

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(GlobSyntaxError):
            path_glob(["**"], ["a\x00b"])

    def test_bad_input_not_silently_swallowed_by_empty_rules(self) -> None:
        with self.assertRaises(TypeError):
            path_glob([], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(0, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_glob(False, [])  # type: ignore[arg-type]


class TestDataclasses(unittest.TestCase):
    def test_glob_result_frozen(self) -> None:
        result = GlobResult(matches=("a",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.matches = ()  # type: ignore[misc]

    def test_glob_result_equality(self) -> None:
        self.assertEqual(GlobResult(("a",)), GlobResult(("a",)))
        self.assertNotEqual(GlobResult(("a",)), GlobResult(("b",)))

    def test_glob_rule_default_not_negated(self) -> None:
        self.assertFalse(GlobRule("x").negated)


if __name__ == "__main__":
    unittest.main()
