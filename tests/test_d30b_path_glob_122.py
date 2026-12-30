import dataclasses
import unittest

from repo_ready.d30b_path_glob_122 import (
    MAX_LENGTH,
    GlobError,
    GlobPattern,
    compile_pattern,
    filter_paths,
    glob_match,
    sort_paths,
    validate_path,
)


class TestSegmentWildcards(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/app.py", "src/app.py"))
        self.assertFalse(glob_match("src/app.py", "src/app.pyc"))
        self.assertFalse(glob_match("src/app.py", "src"))

    def test_star_stays_within_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/app.py"))
        self.assertFalse(glob_match("src/*.py", "src/.py.py"))
        self.assertFalse(glob_match("src/*.py", "src/pkg/app.py"))
        self.assertTrue(glob_match("*", "README"))
        self.assertFalse(glob_match("*", "a/b"))

    def test_star_matches_empty_run(self) -> None:
        self.assertTrue(glob_match("a*b", "ab"))
        self.assertTrue(glob_match("a*b", "axxb"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(glob_match("file?.txt", "file1.txt"))
        self.assertFalse(glob_match("file?.txt", "file.txt"))
        self.assertFalse(glob_match("file?.txt", "file12.txt"))

    def test_bracket_sets_and_ranges(self) -> None:
        self.assertTrue(glob_match("v[0-9].txt", "v7.txt"))
        self.assertFalse(glob_match("v[0-9].txt", "vx.txt"))
        self.assertTrue(glob_match("[abc]", "b"))
        self.assertFalse(glob_match("[abc]", "d"))

    def test_negated_bracket(self) -> None:
        self.assertTrue(glob_match("[!abc]", "d"))
        self.assertFalse(glob_match("[!abc]", "a"))

    def test_literal_close_bracket_and_dash(self) -> None:
        self.assertTrue(glob_match("[]]", "]"))
        self.assertTrue(glob_match("[!]]", "x"))
        self.assertFalse(glob_match("[!]]", "]"))
        self.assertTrue(glob_match("[a-]", "-"))

    def test_escapes_are_literal(self) -> None:
        self.assertTrue(glob_match(r"a\*b", "a*b"))
        self.assertFalse(glob_match(r"a\*b", "axb"))
        self.assertTrue(glob_match(r"\[x]", "[x]"))
        self.assertTrue(glob_match(r"\!x", "!x"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(glob_match("a+b(c).txt", "a+b(c).txt"))
        self.assertFalse(glob_match("a.b", "axb"))

    def test_leading_dot_needs_literal_dot(self) -> None:
        self.assertFalse(glob_match("*", ".env"))
        self.assertFalse(glob_match("?env", ".env"))
        self.assertFalse(glob_match("[.]env", ".env"))
        self.assertTrue(glob_match(".*", ".env"))
        self.assertTrue(glob_match(r"\.env", ".env"))
        self.assertTrue(glob_match("*.env", "prod.env"))


class TestGlobstar(unittest.TestCase):
    def test_matches_zero_or_more_segments(self) -> None:
        for path in ("a.py", "src/a.py", "src/pkg/deep/a.py"):
            self.assertTrue(glob_match("**/a.py", path), path)
        self.assertTrue(glob_match("src/**", "src/x"))
        self.assertTrue(glob_match("src/**", "src/x/y"))
        self.assertFalse(glob_match("src/**/b", "src/a"))

    def test_middle_globstar(self) -> None:
        self.assertTrue(glob_match("a/**/b", "a/b"))
        self.assertTrue(glob_match("a/**/b", "a/x/y/b"))
        self.assertFalse(glob_match("a/**/b", "a/x/y/c"))

    def test_consecutive_globstars(self) -> None:
        self.assertTrue(glob_match("**/**/x", "x"))
        self.assertTrue(glob_match("**/**/x", "a/b/x"))

    def test_globstar_alone_matches_everything_visible(self) -> None:
        self.assertTrue(glob_match("**", "a"))
        self.assertTrue(glob_match("**", "a/b/c"))

    def test_globstar_skips_hidden_segments(self) -> None:
        self.assertFalse(glob_match("**/x", ".git/x"))
        self.assertFalse(glob_match("**", ".git"))
        self.assertTrue(glob_match("**/.git/x", ".git/x"))

    def test_globstar_must_be_whole_segment(self) -> None:
        for pattern in ("a**", "**b", "a/x**y/b", "***"):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)
        self.assertTrue(glob_match(r"a\**", "a*bc"))


class TestCompilePattern(unittest.TestCase):
    def test_negation_prefix(self) -> None:
        rule = compile_pattern("!build/**")
        self.assertTrue(rule.negated)
        self.assertEqual(rule.source, "build/**")
        self.assertTrue(rule.matches("build/out.o"))

    def test_plain_rule(self) -> None:
        rule = compile_pattern("*.md")
        self.assertFalse(rule.negated)
        self.assertEqual(rule, compile_pattern("*.md"))
        self.assertNotEqual(rule, compile_pattern("!*.md"))

    def test_double_bang_is_literal_after_first(self) -> None:
        rule = compile_pattern("!!x")
        self.assertTrue(rule.negated)
        self.assertTrue(rule.matches("!x"))

    def test_pattern_is_frozen(self) -> None:
        rule = compile_pattern("a")
        self.assertIsInstance(rule, GlobPattern)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.negated = True  # type: ignore[misc]

    def test_glob_match_rejects_negation(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("!a", "a")

    def test_invalid_patterns(self) -> None:
        bad = [
            "",
            "!",
            "/abs",
            "a//b",
            "a/",
            "../x",
            "a/../b",
            "a/..",
            "./a",
            "a/./b",
            "a\n",
            "a\x00b",
            "a\tb",
            "a\x7f",
            "a\x85b",
            "[abc",
            "[]",
            "[!]",
            "[z-a]",
            "a\\",
            "[a/b]",
            "x" * (MAX_LENGTH + 1),
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_non_string_pattern(self) -> None:
        for value in (None, 1, b"a", ["a"]):
            with self.subTest(value=value), self.assertRaises(GlobError):
                compile_pattern(value)

    def test_length_boundary(self) -> None:
        self.assertTrue(compile_pattern("x" * MAX_LENGTH).matches("x" * MAX_LENGTH))
        self.assertTrue(compile_pattern("!" + "x" * MAX_LENGTH).negated)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compile_pattern("")


class TestValidatePath(unittest.TestCase):
    def test_valid_paths_returned_unchanged(self) -> None:
        for path in ("a", "src/pkg/mod.py", ".hidden/x", "a b/c*d"):
            self.assertEqual(validate_path(path), path)

    def test_invalid_paths(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "a//b",
            "a/",
            "..",
            "../a",
            "a/../../b",
            ".",
            "a/./b",
            "a\\b",
            "..\\a",
            "a\n",
            "a\rb",
            "a\x00",
            "a\x9f",
            "x" * (MAX_LENGTH + 1),
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_non_string_path(self) -> None:
        for value in (None, 3, b"a"):
            with self.subTest(value=value), self.assertRaises(GlobError):
                validate_path(value)

    def test_length_boundary(self) -> None:
        self.assertEqual(len(validate_path("x" * MAX_LENGTH)), MAX_LENGTH)

    def test_matching_validates_path(self) -> None:
        with self.assertRaises(GlobError):
            glob_match("**", "../secret")
        with self.assertRaises(GlobError):
            compile_pattern("*").matches("/abs")


class TestSortPaths(unittest.TestCase):
    def test_segment_order_and_dedup(self) -> None:
        self.assertEqual(
            sort_paths(["a.txt", "b", "a/z", "a/b", "a.txt", "A"]),
            ("A", "a/b", "a/z", "a.txt", "b"),
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(GlobError):
            sort_paths("abc")
        with self.assertRaises(GlobError):
            sort_paths(["ok", "../bad"])


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/app.py",
        "src/app.tmp",
        "src/pkg/util.py",
        "src/pkg/cache.tmp",
        "docs/index.md",
        "README.md",
        ".env",
    ]

    def test_positive_rules(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["**/*.py"]),
            ("src/app.py", "src/pkg/util.py"),
        )

    def test_negation_excludes(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["src/**", "!**/*.tmp"]),
            ("src/app.py", "src/pkg/util.py"),
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/pkg/**", "src/pkg/util.py"]
        self.assertEqual(
            filter_paths(self.PATHS, rules),
            ("src/app.py", "src/app.tmp", "src/pkg/util.py"),
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["!**"]), ())

    def test_hidden_files_need_explicit_rule(self) -> None:
        self.assertNotIn(".env", filter_paths(self.PATHS, ["**"]))
        self.assertEqual(filter_paths(self.PATHS, [".*"]), (".env",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())
        self.assertEqual(filter_paths(self.PATHS, []), ())

    def test_deterministic_sorted_deduplicated(self) -> None:
        shuffled = ["b/x.md", "a.md", "a/z.md", "b/x.md", "a/b.md"]
        first = filter_paths(shuffled, ["**/*.md"])
        self.assertEqual(first, ("a/b.md", "a/z.md", "a.md", "b/x.md"))
        self.assertEqual(first, filter_paths(reversed(shuffled), ["**/*.md"]))

    def test_accepts_generators(self) -> None:
        self.assertEqual(filter_paths((p for p in ["a", "b"]), ["a"]), ("a",))

    def test_malformed_path_rejects_call(self) -> None:
        for bad in ("../etc/passwd", "/abs", "", None, "a\n"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                filter_paths(["ok", bad], ["**"])  # type: ignore[list-item]

    def test_malformed_rule_rejects_call(self) -> None:
        for bad in ("../x", "!", "[a", None, "a**"):
            with self.subTest(bad=bad), self.assertRaises(GlobError):
                filter_paths(["ok"], ["**", bad])  # type: ignore[list-item]

    def test_string_instead_of_collection(self) -> None:
        with self.assertRaises(GlobError):
            filter_paths("abc", ["*"])
        with self.assertRaises(GlobError):
            filter_paths(["abc"], "*")


if __name__ == "__main__":
    unittest.main()
