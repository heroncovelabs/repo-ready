import unittest

from repo_ready.d28a_path_allowlist_004 import (
    PathAllowlistError,
    PathDecision,
    evaluate_path,
    filter_paths,
    match_path,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_collapses_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py"), "src/pkg/a.py")

    def test_strips_trailing_slash(self) -> None:
        self.assertEqual(normalize_path("src/pkg/"), "src/pkg")

    def test_single_segment_is_accepted(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "must be a str"):
                normalize_path(bad)

    def test_rejects_empty_and_whitespace(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
                normalize_path(bad)

    def test_rejects_dot_only_as_empty_after_normalization(self) -> None:
        for bad in (".", "./", "./."):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "empty after normalization"):
                normalize_path(bad)

    def test_rejects_absolute_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            normalize_path("/etc/passwd")

    def test_rejects_parent_traversal_at_any_depth(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/b/.."):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
                normalize_path(bad)

    def test_dotdot_inside_a_name_is_not_traversal(self) -> None:
        self.assertEqual(normalize_path("a..b/c..d"), "a..b/c..d")

    def test_rejects_backslash_separators(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "backslashes"):
            normalize_path("src\\pkg\\a.py")

    def test_rejects_nul_byte(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL byte"):
            normalize_path("src/a\x00.py")

    def test_error_message_names_original_value(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'a/\.\./b'"):
            normalize_path("a/../b")


class TestNormalizePattern(unittest.TestCase):
    def test_keeps_glob_characters(self) -> None:
        self.assertEqual(normalize_pattern("./src/**/*.py"), "src/**/*.py")

    def test_rejects_same_malformed_inputs_as_paths(self) -> None:
        for bad, message in (
            ("", "must not be empty"),
            (None, "must be a str"),
            ("/abs/*", "is absolute"),
            ("src/../*", "'..' traversal"),
            ("src\\*", "backslashes"),
            (".", "empty after normalization"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, message):
                normalize_pattern(bad)


class TestMatchPath(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(match_path("src/a.py", "src/b.py"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/*.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_path("src/pkg/a.py", "src/*.py"))

    def test_question_mark_matches_single_character(self) -> None:
        self.assertTrue(match_path("src/ab.py", "src/a?.py"))
        self.assertFalse(match_path("src/abc.py", "src/a?.py"))

    def test_character_class(self) -> None:
        self.assertTrue(match_path("src/a1.py", "src/a[0-9].py"))
        self.assertFalse(match_path("src/ax.py", "src/a[0-9].py"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_path("SRC/a.py", "src/*.py"))
        self.assertFalse(match_path("src/A.py", "src/a.py"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/**/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_path("src/x/y/z/a.py", "src/**/a.py"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_path("deep/x/a.py", "**/a.py"))
        self.assertTrue(match_path("a.py", "**/a.py"))

    def test_trailing_double_star_matches_descendants_only_by_pattern(self) -> None:
        self.assertTrue(match_path("docs/a/b.md", "docs/**"))
        self.assertTrue(match_path("docs", "docs/**"))

    def test_pattern_does_not_implicitly_cover_subtree(self) -> None:
        self.assertFalse(match_path("src/pkg/a.py", "src/pkg"))

    def test_double_star_not_whole_segment_acts_like_star(self) -> None:
        self.assertTrue(match_path("src/ab/c.py", "src/a*/c.py"))
        self.assertFalse(match_path("src/x/y/c.py", "src/a*/c.py"))

    def test_multiple_double_stars(self) -> None:
        self.assertTrue(match_path("a/x/b/y/c.py", "a/**/b/**/c.py"))
        self.assertFalse(match_path("a/x/c.py", "a/**/b/**/c.py"))

    def test_path_longer_than_pattern_fails(self) -> None:
        self.assertFalse(match_path("a/b/c", "a/b"))

    def test_path_shorter_than_pattern_fails(self) -> None:
        self.assertFalse(match_path("a", "a/b"))

    def test_match_rejects_traversal_in_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            match_path("../a.py", "*.py")

    def test_match_rejects_non_string_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            match_path("a.py", 7)


class TestEvaluatePath(unittest.TestCase):
    def test_empty_allowlist_allows_nothing(self) -> None:
        decision = evaluate_path("src/a.py")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_allow, ())
        self.assertEqual(decision.reason, "denied: no allowlist pattern matches")

    def test_allowlist_match_is_allowed(self) -> None:
        decision = evaluate_path("src/a.py", ["src/*.py"])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_allow, ("src/*.py",))
        self.assertEqual(decision.reason, "allowed: matches allowlist pattern src/*.py")

    def test_denylist_overrides_allowlist(self) -> None:
        decision = evaluate_path("src/secret.py", ["src/**"], ["**/secret.py"])
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_deny, ("**/secret.py",))
        self.assertEqual(decision.matched_allow, ("src/**",))
        self.assertEqual(decision.reason, "denied: matches denylist pattern **/secret.py")

    def test_denylist_without_allow_match_is_denied(self) -> None:
        decision = evaluate_path("src/a.py", ["docs/**"], ["src/*.py"])
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_allow, ())

    def test_matched_patterns_sorted_and_deduplicated(self) -> None:
        decision = evaluate_path("src/a.py", ["src/*.py", "src/a.py", "./src/*.py", "**"])
        self.assertEqual(decision.matched_allow, ("**", "src/*.py", "src/a.py"))

    def test_returned_path_is_normalized(self) -> None:
        decision = evaluate_path("./src//a.py", ["src/a.py"])
        self.assertEqual(decision.path, "src/a.py")
        self.assertIsInstance(decision, PathDecision)

    def test_decision_is_frozen(self) -> None:
        decision = evaluate_path("a.py", ["*.py"])
        with self.assertRaises(AttributeError):
            decision.allowed = False  # type: ignore[misc]

    def test_allow_accepts_any_iterable(self) -> None:
        decision = evaluate_path("a.py", (p for p in ["*.py"]))
        self.assertTrue(decision.allowed)

    def test_rejects_string_as_pattern_collection(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            evaluate_path("a.py", "*.py")

    def test_rejects_bytes_as_deny_collection(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a sequence"):
            evaluate_path("a.py", ["*.py"], b"*.py")

    def test_rejects_non_iterable_collection(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence of patterns, not int"):
            evaluate_path("a.py", 5)

    def test_rejects_non_string_allow_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow entries must be str, got int"):
            evaluate_path("a.py", ["*.py", 1])

    def test_rejects_non_string_deny_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny entries must be str, got NoneType"):
            evaluate_path("a.py", ["*.py"], [None])

    def test_rejects_malformed_allow_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            evaluate_path("a.py", ["../*.py"])

    def test_rejects_empty_deny_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            evaluate_path("a.py", ["*.py"], [""])

    def test_rejects_malformed_path_even_with_empty_rules(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            evaluate_path("/a.py")


class TestFilterPaths(unittest.TestCase):
    def test_returns_sorted_allowed_paths(self) -> None:
        result = filter_paths(["src/b.py", "src/a.py", "docs/x.md"], ["src/*.py"])
        self.assertEqual(result, ("src/a.py", "src/b.py"))

    def test_empty_paths_gives_empty_tuple(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())

    def test_empty_allowlist_gives_empty_tuple(self) -> None:
        self.assertEqual(filter_paths(["a.py"]), ())

    def test_deduplicates_after_normalization(self) -> None:
        result = filter_paths(["./src/a.py", "src//a.py", "src/a.py"], ["src/*"])
        self.assertEqual(result, ("src/a.py",))

    def test_deny_removes_paths(self) -> None:
        result = filter_paths(["src/a.py", "src/b.py"], ["src/*"], ["src/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_output_order_is_independent_of_input_order(self) -> None:
        paths = ["z.py", "a.py", "m/k.py", "m.py"]
        self.assertEqual(filter_paths(paths, ["**"]), filter_paths(reversed(paths), ["**"]))
        self.assertEqual(filter_paths(paths, ["**"]), ("a.py", "m.py", "m/k.py", "z.py"))

    def test_rejects_string_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "paths must be a sequence of paths, not str"):
            filter_paths("a.py", ["*.py"])

    def test_rejects_non_iterable_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not int"):
            filter_paths(3, ["*.py"])

    def test_malformed_path_raises_even_when_denied(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            filter_paths(["src/a.py", "../etc/passwd"], ["src/*"], ["src/*"])

    def test_non_string_path_entry_raises(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "path must be a str, got int"):
            filter_paths(["a.py", 4], ["*.py"])

    def test_malformed_allow_raises_even_with_no_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow entries must be str"):
            filter_paths([], [None])


if __name__ == "__main__":
    unittest.main()
