import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_034 import (
    Decision,
    PathAllowlistError,
    PathPolicy,
    evaluate_path,
    evaluate_paths,
    filter_allowed_paths,
    match_pattern,
    normalize_pattern,
    normalize_repo_path,
)


class NormalizePathTests(unittest.TestCase):
    def test_plain_path_is_unchanged(self) -> None:
        self.assertEqual(normalize_repo_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_repo_path("README.md"), "README.md")

    def test_leading_dot_slash_is_collapsed(self) -> None:
        self.assertEqual(normalize_repo_path("./src/a.py"), "src/a.py")

    def test_double_slashes_are_collapsed(self) -> None:
        self.assertEqual(normalize_repo_path("src//pkg///a.py"), "src/pkg/a.py")

    def test_inner_dot_segments_are_collapsed(self) -> None:
        self.assertEqual(normalize_repo_path("src/./pkg/./a.py"), "src/pkg/a.py")

    def test_trailing_slash_is_dropped(self) -> None:
        self.assertEqual(normalize_repo_path("src/pkg/"), "src/pkg")

    def test_dotfile_is_not_treated_as_dot_segment(self) -> None:
        self.assertEqual(normalize_repo_path(".github/x.yml"), ".github/x.yml")

    def test_dots_inside_name_are_kept(self) -> None:
        self.assertEqual(normalize_repo_path("a..b/c...d"), "a..b/c...d")

    def test_colon_inside_relative_name_is_allowed(self) -> None:
        self.assertEqual(normalize_repo_path("a:b/c"), "a:b/c")

    def test_non_str_raises_type_error(self) -> None:
        for bad in (None, 3, b"src/a.py", ["src/a.py"]):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                normalize_repo_path(bad)  # type: ignore[arg-type]

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            normalize_repo_path("")

    def test_root_only_is_rejected(self) -> None:
        for bad in (".", "./", "./."):
            with self.subTest(value=bad), self.assertRaisesRegex(
                PathAllowlistError, "does not name a file"
            ):
                normalize_repo_path(bad)

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
            normalize_repo_path("/etc/passwd")

    def test_double_slash_is_treated_as_absolute(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
            normalize_repo_path("//")

    def test_drive_letter_is_rejected(self) -> None:
        for bad in ("C:/x", "c:", "D:\\x"):
            with self.subTest(value=bad), self.assertRaises(PathAllowlistError):
                normalize_repo_path(bad)

    def test_parent_traversal_is_rejected(self) -> None:
        for bad in ("..", "../a", "a/../b", "a/b/..", "a//../b"):
            with self.subTest(value=bad), self.assertRaisesRegex(
                PathAllowlistError, "traversal"
            ):
                normalize_repo_path(bad)

    def test_backslash_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "POSIX"):
            normalize_repo_path("src\\a.py")

    def test_nul_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden character"):
            normalize_repo_path("src/a\x00.py")

    def test_control_characters_are_rejected(self) -> None:
        for bad in ("src/a\n.py", "src/\ta", "src/\x7f"):
            with self.subTest(value=repr(bad)), self.assertRaisesRegex(
                PathAllowlistError, "control character"
            ):
                normalize_repo_path(bad)

    def test_error_type_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


class NormalizePatternTests(unittest.TestCase):
    def test_plain_pattern_unchanged(self) -> None:
        self.assertEqual(normalize_pattern("src/*.py"), "src/*.py")

    def test_pattern_segments_are_collapsed(self) -> None:
        self.assertEqual(normalize_pattern("./src//**/"), "src/**")

    def test_recursive_whole_segment_allowed(self) -> None:
        self.assertEqual(normalize_pattern("**/*.md"), "**/*.md")

    def test_partial_recursive_segment_rejected(self) -> None:
        for bad in ("src/a**", "**b/c", "x/a**b/y"):
            with self.subTest(value=bad), self.assertRaisesRegex(
                PathAllowlistError, "whole path segment"
            ):
                normalize_pattern(bad)

    def test_traversal_in_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            normalize_pattern("src/../*")

    def test_absolute_pattern_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
            normalize_pattern("/src/*")

    def test_pattern_matching_nothing_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "matches no path"):
            normalize_pattern("./")

    def test_non_str_pattern_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_pattern(None)  # type: ignore[arg-type]


class MatchPatternTests(unittest.TestCase):
    def test_exact_match(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))

    def test_exact_mismatch(self) -> None:
        self.assertFalse(match_pattern("src/a.py", "src/b.py"))

    def test_star_matches_within_segment(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertTrue(match_pattern("src/*.py", "src/.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_pattern("a?c", "abc"))
        self.assertFalse(match_pattern("a?c", "ac"))
        self.assertFalse(match_pattern("a?c", "a/c"))

    def test_bracket_class(self) -> None:
        self.assertTrue(match_pattern("file[0-9].txt", "file7.txt"))
        self.assertFalse(match_pattern("file[0-9].txt", "fileX.txt"))
        self.assertFalse(match_pattern("file[!0-9].txt", "file7.txt"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("SRC/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.PY", "src/a.py"))

    def test_pattern_must_match_whole_path(self) -> None:
        self.assertFalse(match_pattern("src", "src/a.py"))
        self.assertFalse(match_pattern("a.py", "src/a.py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_pattern("src/**", "src"))

    def test_recursive_matches_one_segment(self) -> None:
        self.assertTrue(match_pattern("src/**", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_pattern("src/**", "src/a/b/c.py"))

    def test_recursive_leading(self) -> None:
        self.assertTrue(match_pattern("**/*.md", "README.md"))
        self.assertTrue(match_pattern("**/*.md", "docs/guide/intro.md"))
        self.assertFalse(match_pattern("**/*.md", "docs/guide/intro.txt"))

    def test_recursive_in_middle(self) -> None:
        self.assertTrue(match_pattern("a/**/z", "a/z"))
        self.assertTrue(match_pattern("a/**/z", "a/b/c/z"))
        self.assertFalse(match_pattern("a/**/z", "b/a/z"))

    def test_lone_recursive_matches_everything(self) -> None:
        self.assertTrue(match_pattern("**", "a"))
        self.assertTrue(match_pattern("**", "a/b/c"))

    def test_match_normalizes_both_sides(self) -> None:
        self.assertTrue(match_pattern("./src/*.py", "src//a.py"))

    def test_match_rejects_traversal_path(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("**", "../etc/passwd")

    def test_match_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            match_pattern(1, "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            match_pattern("a", 1)  # type: ignore[arg-type]


class PathPolicyTests(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        policy = PathPolicy()
        self.assertEqual(policy.allow, ())
        self.assertEqual(policy.deny, ())

    def test_patterns_are_sorted_and_deduplicated(self) -> None:
        policy = PathPolicy(allow=["src/*.py", "docs/**", "src/*.py"], deny=["b", "a"])
        self.assertEqual(policy.allow, ("docs/**", "src/*.py"))
        self.assertEqual(policy.deny, ("a", "b"))

    def test_equal_policies_compare_equal(self) -> None:
        self.assertEqual(PathPolicy(allow=["b", "a"]), PathPolicy(allow=("a", "b")))

    def test_patterns_are_normalized(self) -> None:
        self.assertEqual(PathPolicy(allow=["./src//*.py"]).allow, ("src/*.py",))

    def test_policy_is_frozen(self) -> None:
        policy = PathPolicy(allow=["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.allow = ("b",)  # type: ignore[misc]

    def test_string_instead_of_list_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "not a single string"):
            PathPolicy(allow="src/*.py")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "not a single string"):
            PathPolicy(deny="src/*.py")  # type: ignore[arg-type]

    def test_non_iterable_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PathPolicy(allow=5)  # type: ignore[arg-type]

    def test_malformed_entry_reports_field_and_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"allow\[1\]"):
            PathPolicy(allow=["a", None])  # type: ignore[list-item]
        with self.assertRaisesRegex(PathAllowlistError, r"deny\[0\]"):
            PathPolicy(deny=["../x"])

    def test_empty_entry_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"allow\[0\]"):
            PathPolicy(allow=[""])

    def test_bad_pattern_in_policy_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "whole path segment"):
            PathPolicy(allow=["src/a**"])

    def test_iterable_entries_are_consumed_once(self) -> None:
        policy = PathPolicy(allow=iter(["b", "a"]))  # type: ignore[arg-type]
        self.assertEqual(policy.allow, ("a", "b"))


class EvaluatePathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(
            allow=["src/**", "docs/*.md"],
            deny=["src/secret/**", "src/**/*.pyc"],
        )

    def test_allowed_path_reports_rule(self) -> None:
        decision = evaluate_path(self.policy, "src/pkg/a.py")
        self.assertEqual(
            decision,
            Decision("src/pkg/a.py", True, "allowed", "src/**"),
        )

    def test_not_allowlisted_path(self) -> None:
        decision = evaluate_path(self.policy, "tests/t.py")
        self.assertEqual(decision, Decision("tests/t.py", False, "not_allowlisted", None))

    def test_deny_overrides_allow(self) -> None:
        decision = evaluate_path(self.policy, "src/secret/key.pem")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied_by_rule")
        self.assertEqual(decision.rule, "src/secret/**")

    def test_deny_glob_inside_allowed_tree(self) -> None:
        decision = evaluate_path(self.policy, "src/a/b.pyc")
        self.assertEqual(decision.reason, "denied_by_rule")
        self.assertEqual(decision.rule, "src/**/*.pyc")

    def test_deny_rule_matches_its_directory_itself(self) -> None:
        self.assertEqual(evaluate_path(self.policy, "src/secret").reason, "denied_by_rule")
        restrictive = PathPolicy(allow=["**"], deny=["src/secret/**"])
        self.assertEqual(evaluate_path(restrictive, "src/secret").reason, "denied_by_rule")

    def test_single_star_allow(self) -> None:
        self.assertTrue(evaluate_path(self.policy, "docs/index.md").allowed)
        self.assertFalse(evaluate_path(self.policy, "docs/a/index.md").allowed)

    def test_empty_policy_allows_nothing(self) -> None:
        decision = evaluate_path(PathPolicy(), "a.py")
        self.assertEqual(decision.reason, "not_allowlisted")

    def test_deny_only_policy_allows_nothing(self) -> None:
        decision = evaluate_path(PathPolicy(deny=["**"]), "a.py")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied_by_rule")

    def test_path_is_normalized_in_decision(self) -> None:
        decision = evaluate_path(self.policy, "./src//pkg/a.py")
        self.assertEqual(decision.path, "src/pkg/a.py")

    def test_rule_choice_is_deterministic(self) -> None:
        policy = PathPolicy(allow=["src/*.py", "src/a.py", "**/*.py"])
        self.assertEqual(evaluate_path(policy, "src/a.py").rule, "**/*.py")

    def test_invalid_path_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_path(self.policy, "src/../x")

    def test_non_policy_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_path(["src/**"], "src/a.py")  # type: ignore[arg-type]

    def test_decision_is_frozen(self) -> None:
        decision = evaluate_path(self.policy, "src/a.py")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class EvaluatePathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=["src/**"], deny=["src/secret/**"])

    def test_empty_input_gives_empty_output(self) -> None:
        self.assertEqual(evaluate_paths(self.policy, []), ())

    def test_output_sorted_by_normalized_path(self) -> None:
        decisions = evaluate_paths(self.policy, ["src/z.py", "README", "src/a.py"])
        self.assertEqual([d.path for d in decisions], ["README", "src/a.py", "src/z.py"])

    def test_duplicates_collapse_after_normalization(self) -> None:
        decisions = evaluate_paths(self.policy, ["src/a.py", "./src//a.py", "src/a.py"])
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].path, "src/a.py")

    def test_order_independent_of_input_order(self) -> None:
        forward = evaluate_paths(self.policy, ["b", "a", "src/x"])
        backward = evaluate_paths(self.policy, ["src/x", "a", "b"])
        self.assertEqual(forward, backward)

    def test_one_bad_path_fails_whole_batch(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_paths(self.policy, ["src/a.py", "../escape"])

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "not a single string"):
            evaluate_paths(self.policy, "src/a.py")  # type: ignore[arg-type]

    def test_non_str_item_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_paths(self.policy, ["src/a.py", 7])  # type: ignore[list-item]


class FilterAllowedPathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=["src/**", "docs/*.md"], deny=["src/secret/**"])

    def test_returns_only_allowed_sorted_unique(self) -> None:
        result = filter_allowed_paths(
            self.policy,
            ["src/b.py", "src/secret/k", "other.txt", "./src/b.py", "docs/x.md"],
        )
        self.assertEqual(result, ("docs/x.md", "src/b.py"))

    def test_empty_input(self) -> None:
        self.assertEqual(filter_allowed_paths(self.policy, []), ())

    def test_empty_policy_filters_everything(self) -> None:
        self.assertEqual(filter_allowed_paths(PathPolicy(), ["a", "b"]), ())

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(filter_allowed_paths(self.policy, ["src/a"]), tuple)

    def test_invalid_path_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            filter_allowed_paths(self.policy, ["/abs/path"])


if __name__ == "__main__":
    unittest.main()
