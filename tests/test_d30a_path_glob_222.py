import dataclasses
import unittest

from repo_ready.d30a_path_glob_222 import (
    GlobError,
    GlobRule,
    compile_pattern,
    filter_paths,
    match_path,
    parse_rule,
    parse_rules,
    sort_paths,
    validate_path,
)


def matches(pattern: str, path: str) -> bool:
    return GlobRule(pattern).matches(path)


class TestWildcards(unittest.TestCase):
    def test_literal_matches_whole_path_only(self) -> None:
        self.assertTrue(matches("src/a.py", "src/a.py"))
        self.assertFalse(matches("src/a.py", "src/a.pyc"))
        self.assertFalse(matches("a.py", "src/a.py"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(matches("*.py", "a.py"))
        self.assertTrue(matches("*.py", "a.b.py"))
        self.assertFalse(matches("*.py", "src/a.py"))
        self.assertTrue(matches("src/*", "src/a.py"))
        self.assertFalse(matches("src/*", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(matches("?.txt", "a.txt"))
        self.assertFalse(matches("?.txt", "ab.txt"))
        self.assertFalse(matches("a?b", "a/b"))

    def test_character_classes(self) -> None:
        self.assertTrue(matches("file[0-9].log", "file7.log"))
        self.assertFalse(matches("file[0-9].log", "filex.log"))
        self.assertTrue(matches("[!a]x", "bx"))
        self.assertFalse(matches("[!a]x", "ax"))
        self.assertTrue(matches("[^a]x", "bx"))
        self.assertTrue(matches("[]]", "]"))
        self.assertTrue(matches("[a-]", "-"))
        self.assertTrue(matches("[\\]]", "]"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(matches("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(matches("a.b", "axb"))

    def test_escapes(self) -> None:
        self.assertTrue(matches("\\*", "*"))
        self.assertFalse(matches("\\*", "a"))
        self.assertTrue(matches("a\\*\\*b", "a**b"))

    def test_hidden_names_need_literal_dot(self) -> None:
        self.assertFalse(matches("*", ".env"))
        self.assertFalse(matches("?env", ".env"))
        self.assertFalse(matches("[.]env", ".env"))
        self.assertTrue(matches(".*", ".env"))
        self.assertTrue(matches("*", "a.b"))


class TestRecursive(unittest.TestCase):
    def test_double_star_matches_zero_or_more_segments(self) -> None:
        for path in ("a.py", "src/a.py", "src/pkg/deep/a.py"):
            self.assertTrue(matches("**/a.py", path), path)
        self.assertTrue(matches("src/**/a.py", "src/a.py"))
        self.assertTrue(matches("src/**/a.py", "src/x/y/a.py"))
        self.assertFalse(matches("src/**/a.py", "lib/a.py"))

    def test_trailing_double_star(self) -> None:
        self.assertTrue(matches("src/**", "src/a"))
        self.assertTrue(matches("src/**", "src/x/y"))
        self.assertFalse(matches("src/**", "src"))
        self.assertTrue(matches("**", "a/b/c"))

    def test_double_star_skips_hidden_segments(self) -> None:
        self.assertFalse(matches("**/a.py", ".git/a.py"))
        self.assertFalse(matches("src/**", "src/.cache/x"))
        self.assertTrue(matches(".git/**", ".git/a.py"))

    def test_double_star_inside_segment_is_rejected(self) -> None:
        for pattern in ("a**", "**b", "src/x**y/z", "***"):
            with self.assertRaises(GlobError, msg=pattern):
                compile_pattern(pattern)


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py", False))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule("\\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!tests/**", "tests/keep.py"]
        self.assertTrue(match_path("src/a.py", rules))
        self.assertFalse(match_path("tests/b.py", rules))
        self.assertTrue(match_path("tests/keep.py", rules))
        self.assertFalse(match_path("README.md", rules))

    def test_no_rules_selects_nothing(self) -> None:
        self.assertFalse(match_path("a", []))
        self.assertEqual(filter_paths(["a", "b"], []), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(filter_paths(["a", "b"], ["!a"]), ())

    def test_rule_is_frozen(self) -> None:
        rule = parse_rule("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_parse_rules_keeps_order(self) -> None:
        self.assertEqual(
            parse_rules(("b", "!a")), (GlobRule("b"), GlobRule("a", negated=True))
        )


class TestFilterAndSort(unittest.TestCase):
    def test_filter_sorts_and_deduplicates(self) -> None:
        paths = ["src/z.py", "src/a.py", "README.md", "src/a.py", "src/pkg/b.py"]
        self.assertEqual(
            filter_paths(paths, ["**/*.py"]), ("src/a.py", "src/pkg/b.py", "src/z.py")
        )

    def test_sort_is_segment_aware(self) -> None:
        self.assertEqual(sort_paths(["a-b", "a/b", "a"]), ("a", "a/b", "a-b"))

    def test_results_are_deterministic(self) -> None:
        paths = [f"d{i % 3}/f{i}.txt" for i in range(12)]
        first = filter_paths(paths, ["**", "!d1/**"])
        self.assertEqual(first, filter_paths(list(reversed(paths)), ["**", "!d1/**"]))
        self.assertTrue(all(not path.startswith("d1/") for path in first))
        self.assertEqual(len(first), 8)

    def test_empty_paths(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(sort_paths(()), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(filter_paths((p for p in ["b", "a"]), iter(["*"])), ("a", "b"))


class TestValidation(unittest.TestCase):
    BAD_TEXT = [
        "", "/abs", "a//b", "a/", "./a", "a/./b", "..", "../a", "a/../b", "a/..",
        "a\n", "a\x00b", "a\tb", "a\x7f",
    ]

    def test_invalid_paths(self) -> None:
        for path in self.BAD_TEXT:
            with self.assertRaises(GlobError, msg=repr(path)):
                validate_path(path)

    def test_invalid_patterns(self) -> None:
        for pattern in self.BAD_TEXT:
            with self.assertRaises(GlobError, msg=repr(pattern)):
                compile_pattern(pattern)

    def test_traversal_in_negated_rule_rejected(self) -> None:
        for rule in ("!../a", "!a/../b", "!", "!/abs", "!a\n"):
            with self.assertRaises(GlobError, msg=repr(rule)):
                parse_rule(rule)

    def test_malformed_classes_and_escapes(self) -> None:
        for pattern in ("[abc", "[!", "[]", "a\\", "[a\\", "[z-a]", "[a-\\"):
            with self.assertRaises(GlobError, msg=pattern):
                compile_pattern(pattern)

    def test_non_string_values(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.assertRaises(GlobError):
                validate_path(value)
            with self.assertRaises(GlobError):
                parse_rule(value)

    def test_collections_must_not_be_strings(self) -> None:
        for bad in ("abc", b"abc", 5, None):
            with self.assertRaises(GlobError):
                filter_paths(bad, ["*"])  # type: ignore[arg-type]
            with self.assertRaises(GlobError):
                filter_paths(["a"], bad)  # type: ignore[arg-type]

    def test_one_bad_entry_rejects_whole_call(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths(["a", "../etc/passwd"], ["**"])
        with self.assertRaises(GlobError):
            filter_paths(["a"], ["*", "[bad"])
        with self.assertRaises(GlobError):
            match_path("a", ["*", None])  # type: ignore[list-item]

    def test_negated_flag_must_be_bool(self) -> None:
        with self.assertRaises(GlobError):
            GlobRule("a", negated="yes")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


if __name__ == "__main__":
    unittest.main()
