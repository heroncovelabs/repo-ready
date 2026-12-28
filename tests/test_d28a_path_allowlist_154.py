import unittest

from repo_ready.d28a_path_allowlist_154 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    allowlist_from_mapping,
    evaluate_paths,
    normalize_path,
    normalize_pattern,
    pattern_matches,
)


class NormalizePathTests(unittest.TestCase):
    def test_plain_path_unchanged(self) -> None:
        self.assertEqual(normalize_path("src/pkg/mod.py"), "src/pkg/mod.py")

    def test_collapses_dot_and_double_slashes(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./mod.py"), "src/pkg/mod.py")

    def test_strips_trailing_slash(self) -> None:
        self.assertEqual(normalize_path("src/pkg/"), "src/pkg")

    def test_single_character_name_is_valid(self) -> None:
        self.assertEqual(normalize_path("a"), "a")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            normalize_path(b"src/a.py")  # type: ignore[arg-type]

    def test_rejects_empty_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            normalize_path("")

    def test_rejects_whitespace_only(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            normalize_path("   ")

    def test_rejects_only_dot_segments(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "does not name any path segment"):
            normalize_path("./.")

    def test_rejects_root_slash(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be repository-relative"):
            normalize_path("/")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_path("/etc/passwd")

    def test_rejects_drive_letter(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_path("C:/repo/a.py")

    def test_rejects_parent_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_path("src/../../secret")

    def test_rejects_leading_parent_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_path("../outside.txt")

    def test_rejects_backslash_separator(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "backslash"):
            normalize_path("src\\pkg\\mod.py")

    def test_rejects_nul_byte(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL byte"):
            normalize_path("src/a\x00.py")

    def test_rejects_glob_characters_in_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not contain glob characters"):
            normalize_path("src/*.py")


class NormalizePatternTests(unittest.TestCase):
    def test_keeps_glob_characters(self) -> None:
        self.assertEqual(normalize_pattern("./src/*.py"), "src/*.py")

    def test_accepts_recursive_segment(self) -> None:
        self.assertEqual(normalize_pattern("src/**/test_*.py"), "src/**/test_*.py")

    def test_rejects_partial_recursive_segment(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "whole path segment"):
            normalize_pattern("src/a**b")

    def test_rejects_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_pattern("src/../*")

    def test_rejects_absolute(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_pattern("/src/*")

    def test_rejects_empty(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            normalize_pattern("")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            normalize_pattern(None)  # type: ignore[arg-type]


class PatternMatchTests(unittest.TestCase):
    def test_exact_match(self) -> None:
        self.assertTrue(pattern_matches("README.md", "README.md"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(pattern_matches("src/a.py", "src/*.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(pattern_matches("src/pkg/a.py", "src/*.py"))

    def test_question_mark_matches_single_character(self) -> None:
        self.assertTrue(pattern_matches("src/ab.py", "src/a?.py"))
        self.assertFalse(pattern_matches("src/abc.py", "src/a?.py"))

    def test_character_class(self) -> None:
        self.assertTrue(pattern_matches("src/b.py", "src/[abc].py"))
        self.assertFalse(pattern_matches("src/d.py", "src/[abc].py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(pattern_matches("tests/test_a.py", "tests/**/test_a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(pattern_matches("tests/x/y/test_a.py", "tests/**/test_*.py"))

    def test_recursive_does_not_match_other_prefix(self) -> None:
        self.assertFalse(pattern_matches("docs/x/test_a.py", "tests/**/test_*.py"))

    def test_leading_recursive(self) -> None:
        self.assertTrue(pattern_matches("a/b/c.lock", "**/*.lock"))

    def test_directory_pattern_grants_subtree(self) -> None:
        self.assertTrue(pattern_matches("src/pkg/deep/mod.py", "src/pkg"))

    def test_glob_directory_grants_subtree(self) -> None:
        self.assertTrue(pattern_matches("src/pkg/mod.py", "src/*"))

    def test_sibling_prefix_is_not_subtree(self) -> None:
        self.assertFalse(pattern_matches("src/package/mod.py", "src/pkg"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(pattern_matches("SRC/a.py", "src/*.py"))

    def test_path_is_normalized_before_matching(self) -> None:
        self.assertTrue(pattern_matches("./src//a.py", "src/*.py"))

    def test_pattern_is_normalized_before_matching(self) -> None:
        self.assertTrue(pattern_matches("src/a.py", "./src/"))

    def test_invalid_path_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            pattern_matches("../a.py", "*.py")


class PathAllowlistTests(unittest.TestCase):
    def test_empty_allowlist_allows_nothing(self) -> None:
        self.assertFalse(PathAllowlist().is_allowed("a.py"))

    def test_allow_pattern_permits_match(self) -> None:
        rules = PathAllowlist(allow=("src/**",))
        self.assertTrue(rules.is_allowed("src/pkg/mod.py"))

    def test_unlisted_path_is_denied(self) -> None:
        rules = PathAllowlist(allow=("src/**",))
        self.assertFalse(rules.is_allowed("docs/index.md"))

    def test_deny_overrides_allow(self) -> None:
        rules = PathAllowlist(allow=("src/**",), deny=("src/secrets/**",))
        self.assertFalse(rules.is_allowed("src/secrets/key.pem"))
        self.assertTrue(rules.is_allowed("src/app.py"))

    def test_deny_without_allow_still_denies(self) -> None:
        rules = PathAllowlist(deny=("src/**",))
        self.assertFalse(rules.is_allowed("src/app.py"))

    def test_patterns_are_sorted_and_deduplicated(self) -> None:
        rules = PathAllowlist(allow=("b/*", "a/*", "./a/*"), deny=("z", "y"))
        self.assertEqual(rules.allow, ("a/*", "b/*"))
        self.assertEqual(rules.deny, ("y", "z"))

    def test_is_allowed_rejects_traversal(self) -> None:
        rules = PathAllowlist(allow=("**",))
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            rules.is_allowed("../etc/passwd")

    def test_string_instead_of_sequence_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            PathAllowlist(allow="src/*")  # type: ignore[arg-type]

    def test_non_iterable_allow_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a sequence"):
            PathAllowlist(allow=5)  # type: ignore[arg-type]

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a string"):
            PathAllowlist(allow=("a", 3))  # type: ignore[arg-type]

    def test_invalid_deny_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny"):
            PathAllowlist(deny=("/abs",))

    def test_is_frozen(self) -> None:
        rules = PathAllowlist(allow=("a",))
        with self.assertRaises(AttributeError):
            rules.allow = ("b",)  # type: ignore[misc]


class EvaluatePathsTests(unittest.TestCase):
    def test_empty_paths_yield_empty_tuple(self) -> None:
        self.assertEqual(evaluate_paths(PathAllowlist(allow=("*",)), []), ())

    def test_decision_reasons(self) -> None:
        rules = PathAllowlist(allow=("src/**",), deny=("src/secret.py",))
        decisions = evaluate_paths(rules, ["src/a.py", "src/secret.py", "docs/b.md"])
        self.assertEqual(
            decisions,
            (
                PathDecision("docs/b.md", False, "unlisted"),
                PathDecision("src/a.py", True, "allow"),
                PathDecision("src/secret.py", False, "deny"),
            ),
        )

    def test_output_sorted_regardless_of_input_order(self) -> None:
        rules = PathAllowlist(allow=("**",))
        forward = evaluate_paths(rules, ["a/x", "b/y", "c/z"])
        backward = evaluate_paths(rules, ["c/z", "b/y", "a/x"])
        self.assertEqual(forward, backward)
        self.assertEqual([d.path for d in forward], ["a/x", "b/y", "c/z"])

    def test_duplicate_and_equivalent_paths_collapse(self) -> None:
        rules = PathAllowlist(allow=("**",))
        decisions = evaluate_paths(rules, ["./a.py", "a.py", "a.py/"])
        self.assertEqual(decisions, (PathDecision("a.py", True, "allow"),))

    def test_rejects_non_allowlist(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            evaluate_paths({"allow": ["*"]}, ["a"])  # type: ignore[arg-type]

    def test_rejects_single_string_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            evaluate_paths(PathAllowlist(), "a.py")

    def test_rejects_non_iterable_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable of strings"):
            evaluate_paths(PathAllowlist(), 3)  # type: ignore[arg-type]

    def test_rejects_malformed_path_item(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            evaluate_paths(PathAllowlist(allow=("**",)), ["a.py", "/abs.py"])

    def test_rejects_traversal_item(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            evaluate_paths(PathAllowlist(allow=("**",)), ["ok.py", "../x"])


class AllowlistFromMappingTests(unittest.TestCase):
    def test_allow_and_deny(self) -> None:
        rules = allowlist_from_mapping({"allow": ["src/**"], "deny": ["src/gen/**"]})
        self.assertEqual(rules, PathAllowlist(allow=("src/**",), deny=("src/gen/**",)))

    def test_deny_optional(self) -> None:
        rules = allowlist_from_mapping({"allow": ["docs/*"]})
        self.assertEqual(rules.deny, ())

    def test_empty_allow_is_valid_and_denies_everything(self) -> None:
        rules = allowlist_from_mapping({"allow": []})
        self.assertFalse(rules.is_allowed("a"))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a mapping"):
            allowlist_from_mapping(["allow"])

    def test_rejects_missing_allow(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must define 'allow'"):
            allowlist_from_mapping({"deny": ["a"]})

    def test_rejects_unknown_key(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "unknown keys"):
            allowlist_from_mapping({"allow": ["a"], "allw": ["b"]})

    def test_rejects_string_allow(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            allowlist_from_mapping({"allow": "src/*"})

    def test_rejects_invalid_pattern_in_record(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            allowlist_from_mapping({"allow": ["/etc/*"]})


if __name__ == "__main__":
    unittest.main()
