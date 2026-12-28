import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_094 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    evaluate_paths,
    filter_allowed,
    match_pattern,
    normalize_pattern,
    normalize_repo_path,
)


class NormalizeRepoPathTests(unittest.TestCase):
    def test_plain_path_is_unchanged(self) -> None:
        self.assertEqual(normalize_repo_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_duplicate_slashes_dot_segments_and_trailing_slash_collapse(self) -> None:
        self.assertEqual(normalize_repo_path("./src//pkg/./a.py/"), "src/pkg/a.py")

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_repo_path("README.md"), "README.md")

    def test_non_string_rejected(self) -> None:
        for bad in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                normalize_repo_path(bad)

    def test_empty_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            normalize_repo_path("")

    def test_root_only_rejected(self) -> None:
        for bad in (".", "./", "/", "//"):
            with self.subTest(bad=bad):
                with self.assertRaises(PathAllowlistError):
                    normalize_repo_path(bad)

    def test_absolute_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
            normalize_repo_path("/etc/passwd")

    def test_parent_traversal_rejected(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/..", "src/../../x"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, r"'\.\.'"):
                normalize_repo_path(bad)

    def test_backslash_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden"):
            normalize_repo_path("src\\a.py")

    def test_nul_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden"):
            normalize_repo_path("a\x00b")

    def test_glob_characters_rejected_for_paths(self) -> None:
        for bad in ("a*.py", "a?.py", "a[1].py"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "glob characters"):
                normalize_repo_path(bad)

    def test_dotfile_names_are_valid(self) -> None:
        self.assertEqual(normalize_repo_path(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(normalize_repo_path("...x"), "...x")


class NormalizePatternTests(unittest.TestCase):
    def test_glob_characters_allowed(self) -> None:
        self.assertEqual(normalize_pattern("src//*.py"), "src/*.py")

    def test_whole_segment_recursive_allowed(self) -> None:
        self.assertEqual(normalize_pattern("src/**/x"), "src/**/x")

    def test_partial_recursive_segment_rejected(self) -> None:
        for bad in ("src/a**", "**b/x", "a/x**y"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "entire segment"):
                normalize_pattern(bad)

    def test_traversal_and_absolute_rejected(self) -> None:
        with self.assertRaises(PathAllowlistError):
            normalize_pattern("../*")
        with self.assertRaises(PathAllowlistError):
            normalize_pattern("/*.py")

    def test_empty_and_non_string_rejected(self) -> None:
        with self.assertRaises(PathAllowlistError):
            normalize_pattern("")
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            normalize_pattern(None)


class MatchPatternTests(unittest.TestCase):
    def test_star_matches_single_segment(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_question_mark_and_class(self) -> None:
        self.assertTrue(match_pattern("a?.txt", "ab.txt"))
        self.assertFalse(match_pattern("a?.txt", "a/.txt"))
        self.assertTrue(match_pattern("f[0-9].md", "f7.md"))
        self.assertFalse(match_pattern("f[0-9].md", "fx.md"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/a.py"))
        self.assertTrue(match_pattern("src/**/a.py", "src/x/y/a.py"))
        self.assertFalse(match_pattern("src/**/a.py", "other/a.py"))

    def test_recursive_alone_matches_everything(self) -> None:
        self.assertTrue(match_pattern("**", "a"))
        self.assertTrue(match_pattern("**", "a/b/c"))

    def test_literal_pattern_requires_exact_path(self) -> None:
        self.assertTrue(match_pattern("pyproject.toml", "pyproject.toml"))
        self.assertFalse(match_pattern("pyproject.toml", "pyproject.toml.bak"))
        self.assertFalse(match_pattern("src", "src/a.py"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("*.PY", "a.py"))

    def test_star_does_not_match_empty_segment_across_boundary(self) -> None:
        self.assertFalse(match_pattern("src/*/a.py", "src/a.py"))


class PathAllowlistConstructionTests(unittest.TestCase):
    def test_patterns_normalized_deduped_and_sorted(self) -> None:
        allowlist = PathAllowlist(allow=("src/*.py", "./src//*.py", "docs/**"), deny=("src/b.py",))
        self.assertEqual(allowlist.allow, ("docs/**", "src/*.py"))
        self.assertEqual(allowlist.deny, ("src/b.py",))

    def test_deny_defaults_to_empty(self) -> None:
        self.assertEqual(PathAllowlist(allow=("*",)).deny, ())

    def test_lists_accepted_and_stored_as_tuples(self) -> None:
        allowlist = PathAllowlist(allow=["a"], deny=["b"])  # type: ignore[arg-type]
        self.assertEqual(allowlist.allow, ("a",))
        self.assertIsInstance(allowlist.deny, tuple)

    def test_empty_allow_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "at least one pattern"):
            PathAllowlist(allow=())

    def test_allow_must_be_sequence(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a tuple"):
            PathAllowlist(allow="src/*")  # type: ignore[arg-type]

    def test_deny_must_be_sequence(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a tuple"):
            PathAllowlist(allow=("a",), deny=None)  # type: ignore[arg-type]

    def test_malformed_pattern_reports_index_and_field(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"allow pattern at index 1"):
            PathAllowlist(allow=("ok", "../bad"))
        with self.assertRaisesRegex(PathAllowlistError, r"deny pattern at index 0"):
            PathAllowlist(allow=("ok",), deny=("/abs",))

    def test_non_string_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
            PathAllowlist(allow=(42,))  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        allowlist = PathAllowlist(allow=("a",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            allowlist.allow = ("b",)  # type: ignore[misc]


class PathAllowlistEvaluateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(
            allow=("src/**/*.py", "docs/*.md"),
            deny=("src/**/secret*.py", "src/generated/**"),
        )

    def test_allowed_path(self) -> None:
        decision = self.allowlist.evaluate("./src/pkg/mod.py")
        self.assertEqual(
            decision,
            PathDecision(
                path="src/pkg/mod.py",
                allowed=True,
                matched_allow="src/**/*.py",
                matched_deny=None,
            ),
        )
        self.assertTrue(self.allowlist.is_allowed("src/pkg/mod.py"))

    def test_no_allow_match_is_not_allowed(self) -> None:
        decision = self.allowlist.evaluate("tests/test_x.py")
        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.matched_allow)
        self.assertIsNone(decision.matched_deny)

    def test_deny_overrides_allow(self) -> None:
        decision = self.allowlist.evaluate("src/secret_keys.py")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_allow, "src/**/*.py")
        self.assertEqual(decision.matched_deny, "src/**/secret*.py")

    def test_deny_subtree(self) -> None:
        self.assertFalse(self.allowlist.is_allowed("src/generated/deep/x.py"))

    def test_deny_without_allow_still_reports_deny(self) -> None:
        decision = self.allowlist.evaluate("src/generated/x.txt")
        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.matched_allow)
        self.assertEqual(decision.matched_deny, "src/generated/**")

    def test_first_sorted_pattern_reported_when_several_match(self) -> None:
        allowlist = PathAllowlist(allow=("z/*", "a/*"))
        self.assertEqual(allowlist.evaluate("a/x").matched_allow, "a/*")

    def test_traversal_in_evaluate_rejected(self) -> None:
        with self.assertRaises(PathAllowlistError):
            self.allowlist.evaluate("src/../../etc/passwd")

    def test_non_string_in_evaluate_rejected(self) -> None:
        with self.assertRaises(PathAllowlistError):
            self.allowlist.evaluate(None)  # type: ignore[arg-type]

    def test_decision_is_frozen(self) -> None:
        decision = self.allowlist.evaluate("docs/a.md")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class EvaluatePathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(allow=("src/**",), deny=("src/private/**",))

    def test_empty_input_returns_empty_tuple(self) -> None:
        self.assertEqual(evaluate_paths(self.allowlist, []), ())
        self.assertEqual(filter_allowed(self.allowlist, []), ())

    def test_output_sorted_and_deduplicated(self) -> None:
        decisions = evaluate_paths(
            self.allowlist, ["src/b.py", "./src/a.py", "src//b.py", "src/a.py/"]
        )
        self.assertEqual([d.path for d in decisions], ["src/a.py", "src/b.py"])

    def test_output_independent_of_input_order(self) -> None:
        forward = evaluate_paths(self.allowlist, ["src/z", "src/a", "src/m"])
        backward = evaluate_paths(self.allowlist, ["src/m", "src/a", "src/z"])
        self.assertEqual(forward, backward)

    def test_filter_allowed_returns_only_allowed_sorted(self) -> None:
        result = filter_allowed(
            self.allowlist, ["src/private/key", "docs/readme", "src/c", "src/a"]
        )
        self.assertEqual(result, ("src/a", "src/c"))

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "invalid path at index 2"):
            evaluate_paths(self.allowlist, ["src/a", "src/b", "../escape"])

    def test_empty_string_record_reports_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "invalid path at index 0"):
            evaluate_paths(self.allowlist, [""])

    def test_non_string_record_reports_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "invalid path at index 1"):
            evaluate_paths(self.allowlist, ["src/a", 7])

    def test_single_string_rejected_as_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            evaluate_paths(self.allowlist, "src/a.py")

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_paths(self.allowlist, 5)  # type: ignore[arg-type]

    def test_wrong_allowlist_type_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            evaluate_paths(("src/**",), ["src/a"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            filter_allowed(None, ["src/a"])  # type: ignore[arg-type]

    def test_generator_input_supported(self) -> None:
        result = filter_allowed(self.allowlist, (p for p in ["src/x", "other"]))
        self.assertEqual(result, ("src/x",))

    def test_error_class_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


if __name__ == "__main__":
    unittest.main()
