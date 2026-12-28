import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_024 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    evaluate_paths,
    glob_matches,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_drops_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py"), "src/pkg/a.py")

    def test_trailing_slash_removed(self) -> None:
        self.assertEqual(normalize_path("src/pkg/"), "src/pkg")

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_dot_only_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "does not name any path segment"):
            normalize_path(".")

    def test_empty_string_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            normalize_path("")

    def test_whitespace_only_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            normalize_path("   ")

    def test_surrounding_whitespace_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "leading or trailing whitespace"):
            normalize_path(" src/a.py")

    def test_non_string_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string, got int"):
            normalize_path(3)

    def test_none_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "got NoneType"):
            normalize_path(None)

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_path("/etc/passwd")

    def test_drive_letter_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_path("C:/repo/a.py")

    def test_backslash_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden character"):
            normalize_path("src\\a.py")

    def test_nul_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden character"):
            normalize_path("src/a\x00.py")

    def test_parent_traversal_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            normalize_path("src/../secret")

    def test_leading_parent_traversal_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            normalize_path("../outside.py")

    def test_path_rejects_glob_characters(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "glob characters"):
            normalize_path("src/*.py")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


class TestNormalizePattern(unittest.TestCase):
    def test_globs_allowed(self) -> None:
        self.assertEqual(normalize_pattern("./src/**/*.py"), "src/**/*.py")

    def test_traversal_still_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            normalize_pattern("src/../*.py")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_pattern("/src/*.py")

    def test_pattern_must_name_segment(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern"):
            normalize_pattern("./")


class TestGlobMatches(unittest.TestCase):
    def test_exact_file(self) -> None:
        self.assertTrue(glob_matches("src/a.py", "src/a.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(glob_matches("src/*.py", "src/a.py"))
        self.assertFalse(glob_matches("src/*.py", "src/a.txt"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_matches("src/*.py", "src/pkg/a.py"))

    def test_question_mark_single_char(self) -> None:
        self.assertTrue(glob_matches("src/?.py", "src/a.py"))
        self.assertFalse(glob_matches("src/?.py", "src/ab.py"))

    def test_character_class(self) -> None:
        self.assertTrue(glob_matches("src/[ab].py", "src/b.py"))
        self.assertFalse(glob_matches("src/[ab].py", "src/c.py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(glob_matches("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(glob_matches("src/**/a.py", "src/x/y/z/a.py"))

    def test_recursive_at_start(self) -> None:
        self.assertTrue(glob_matches("**/conftest.py", "tests/unit/conftest.py"))

    def test_recursive_does_not_match_other_name(self) -> None:
        self.assertFalse(glob_matches("**/conftest.py", "tests/unit/other.py"))

    def test_directory_grant_covers_subtree(self) -> None:
        self.assertTrue(glob_matches("src/pkg", "src/pkg/deep/a.py"))

    def test_directory_grant_does_not_cover_sibling_prefix(self) -> None:
        self.assertFalse(glob_matches("src/pkg", "src/pkgextra/a.py"))

    def test_glob_directory_grant_covers_subtree(self) -> None:
        self.assertTrue(glob_matches("src/*", "src/pkg/a.py"))

    def test_shorter_path_not_matched_by_longer_pattern(self) -> None:
        self.assertFalse(glob_matches("src/pkg/a.py", "src"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(glob_matches("src/A.py", "src/a.py"))

    def test_dot_segments_normalized_in_inputs(self) -> None:
        self.assertTrue(glob_matches("./src/*.py", "src//a.py"))

    def test_invalid_path_input_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            glob_matches("src/*.py", "../a.py")

    def test_invalid_pattern_input_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            glob_matches("", "src/a.py")


class TestPathAllowlist(unittest.TestCase):
    def test_empty_allowlist_allows_nothing(self) -> None:
        self.assertFalse(PathAllowlist().is_allowed("src/a.py"))

    def test_allowed_path(self) -> None:
        allowlist = PathAllowlist(allow=("src/**/*.py",))
        self.assertTrue(allowlist.is_allowed("src/pkg/a.py"))

    def test_unlisted_path_denied(self) -> None:
        allowlist = PathAllowlist(allow=("src/**/*.py",))
        self.assertFalse(allowlist.is_allowed("docs/a.py"))

    def test_deny_overrides_allow(self) -> None:
        allowlist = PathAllowlist(allow=("src/**",), deny=("src/secret/**",))
        self.assertTrue(allowlist.is_allowed("src/a.py"))
        self.assertFalse(allowlist.is_allowed("src/secret/key.pem"))

    def test_deny_without_allow_denies(self) -> None:
        self.assertFalse(PathAllowlist(deny=("src/**",)).is_allowed("src/a.py"))

    def test_is_allowed_rejects_traversal(self) -> None:
        allowlist = PathAllowlist(allow=("**",))
        with self.assertRaises(PathAllowlistError):
            allowlist.is_allowed("../etc/passwd")

    def test_patterns_normalized_and_deduplicated_sorted(self) -> None:
        allowlist = PathAllowlist(allow=("./b/*", "a/*", "b/*/"), deny=("z/**", "./z/**"))
        self.assertEqual(allowlist.allow, ("a/*", "b/*"))
        self.assertEqual(allowlist.deny, ("z/**",))

    def test_patterns_with_bad_input_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow"):
            PathAllowlist(allow=("../x",))

    def test_deny_bad_input_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny"):
            PathAllowlist(deny=("/abs",))

    def test_single_string_allow_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            PathAllowlist(allow="src/*.py")  # type: ignore[arg-type]

    def test_non_iterable_allow_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "sequence of strings"):
            PathAllowlist(allow=5)  # type: ignore[arg-type]

    def test_non_string_record_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            PathAllowlist(allow=("src/*", None))  # type: ignore[arg-type]

    def test_non_string_deny_record_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            PathAllowlist(deny=(b"src",))  # type: ignore[arg-type]

    def test_lists_are_normalized_to_tuples(self) -> None:
        allowlist = PathAllowlist(allow=["a/*"], deny=["b/*"])  # type: ignore[arg-type]
        self.assertEqual(allowlist.allow, ("a/*",))
        self.assertEqual(allowlist.deny, ("b/*",))

    def test_frozen(self) -> None:
        allowlist = PathAllowlist(allow=("a/*",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            allowlist.allow = ("b/*",)  # type: ignore[misc]


class TestEvaluatePaths(unittest.TestCase):
    def test_empty_paths_gives_empty_tuple(self) -> None:
        self.assertEqual(evaluate_paths(PathAllowlist(allow=("**",)), []), ())

    def test_output_sorted_and_deduplicated(self) -> None:
        allowlist = PathAllowlist(allow=("src/**",))
        decisions = evaluate_paths(allowlist, ["src/b.py", "./src/a.py", "src//b.py"])
        self.assertEqual([d.path for d in decisions], ["src/a.py", "src/b.py"])

    def test_order_independent_of_input_order(self) -> None:
        allowlist = PathAllowlist(allow=("**",), deny=("c/**",))
        first = evaluate_paths(allowlist, ["c/x", "a/x", "b/x"])
        second = evaluate_paths(allowlist, ["b/x", "c/x", "a/x"])
        self.assertEqual(first, second)

    def test_decision_reports_matched_patterns(self) -> None:
        allowlist = PathAllowlist(allow=("src/*", "src/**/*.py"), deny=("src/gen/**",))
        (decision,) = evaluate_paths(allowlist, ["src/gen/a.py"])
        self.assertEqual(
            decision,
            PathDecision(
                path="src/gen/a.py",
                allowed=False,
                matched_allow=("src/*", "src/**/*.py"),
                matched_deny=("src/gen/**",),
            ),
        )

    def test_allowed_decision_has_no_deny_matches(self) -> None:
        allowlist = PathAllowlist(allow=("src/**",), deny=("docs/**",))
        (decision,) = evaluate_paths(allowlist, ["src/a.py"])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_allow, ("src/**",))
        self.assertEqual(decision.matched_deny, ())

    def test_unmatched_decision(self) -> None:
        (decision,) = evaluate_paths(PathAllowlist(allow=("src/**",)), ["docs/a.md"])
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_allow, ())

    def test_accepts_generator(self) -> None:
        decisions = evaluate_paths(PathAllowlist(allow=("**",)), (p for p in ["a", "b"]))
        self.assertEqual([d.allowed for d in decisions], [True, True])

    def test_rejects_non_allowlist(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            evaluate_paths(["src/*"], ["a"])  # type: ignore[arg-type]

    def test_rejects_single_string_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            evaluate_paths(PathAllowlist(), "a.py")  # type: ignore[arg-type]

    def test_rejects_non_iterable_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable"):
            evaluate_paths(PathAllowlist(), 5)  # type: ignore[arg-type]

    def test_rejects_malformed_record_in_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            evaluate_paths(PathAllowlist(allow=("**",)), ["a.py", 7])  # type: ignore[list-item]

    def test_rejects_traversal_record_in_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            evaluate_paths(PathAllowlist(allow=("**",)), ["src/../x"])

    def test_empty_allowlist_denies_all(self) -> None:
        decisions = evaluate_paths(PathAllowlist(), ["a", "b/c"])
        self.assertEqual([d.allowed for d in decisions], [False, False])


if __name__ == "__main__":
    unittest.main()
