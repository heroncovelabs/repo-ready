import unittest

from repo_ready.d28a_path_allowlist_104 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    evaluate_paths,
    match_pattern,
    normalize_pattern,
    normalize_repo_path,
)


class TestNormalizeRepoPath(unittest.TestCase):
    def test_plain_path_is_unchanged(self) -> None:
        self.assertEqual(normalize_repo_path("src/app/x.py"), "src/app/x.py")

    def test_dot_and_repeated_separators_collapse(self) -> None:
        self.assertEqual(normalize_repo_path("./src//app/./x.py"), "src/app/x.py")

    def test_trailing_slash_is_dropped(self) -> None:
        self.assertEqual(normalize_repo_path("src/app/"), "src/app")

    def test_single_segment_is_accepted(self) -> None:
        self.assertEqual(normalize_repo_path("README.md"), "README.md")

    def test_dotfile_is_not_traversal(self) -> None:
        self.assertEqual(normalize_repo_path(".github/x.yml"), ".github/x.yml")
        self.assertEqual(normalize_repo_path("a/..b/c"), "a/..b/c")

    def test_non_string_is_rejected(self) -> None:
        for bad in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                normalize_repo_path(bad)  # type: ignore[arg-type]

    def test_empty_and_whitespace_are_rejected(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "non-empty"):
                normalize_repo_path(bad)

    def test_surrounding_whitespace_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "leading or trailing whitespace"):
            normalize_repo_path(" a.py")
        with self.assertRaisesRegex(PathAllowlistError, "leading or trailing whitespace"):
            normalize_repo_path("a.py\n")

    def test_root_only_path_is_rejected(self) -> None:
        for bad in (".", "./", "./."):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "does not name a file"):
                normalize_repo_path(bad)

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_repo_path("/etc/passwd")

    def test_drive_letter_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_repo_path("C:/x/y.py")

    def test_parent_traversal_is_rejected(self) -> None:
        for bad in ("..", "../x.py", "a/../../x.py", "a/b/.."):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "traversal"):
                normalize_repo_path(bad)

    def test_backslash_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden character"):
            normalize_repo_path("src\\app\\x.py")

    def test_nul_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "forbidden character"):
            normalize_repo_path("a\x00b.py")

    def test_error_message_names_the_kind_and_value(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"path '\.\./x'"):
            normalize_repo_path("../x")


class TestNormalizePattern(unittest.TestCase):
    def test_plain_pattern_is_normalized(self) -> None:
        self.assertEqual(normalize_pattern("./src//*.py"), "src/*.py")

    def test_dot_means_whole_repository(self) -> None:
        self.assertEqual(normalize_pattern("."), "**")
        self.assertEqual(normalize_pattern("./"), "**")

    def test_pattern_traversal_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            normalize_pattern("src/../*")

    def test_pattern_absolute_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_pattern("/src/*")

    def test_pattern_non_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a string"):
            normalize_pattern(None)  # type: ignore[arg-type]

    def test_pattern_empty_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a non-empty"):
            normalize_pattern("")


class TestMatchPattern(unittest.TestCase):
    def test_exact_match(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src/b.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_char_in_segment(self) -> None:
        self.assertTrue(match_pattern("src/?.py", "src/a.py"))
        self.assertFalse(match_pattern("src/?.py", "src/ab.py"))
        self.assertFalse(match_pattern("src/?.py", "src/.py"))

    def test_character_class(self) -> None:
        self.assertTrue(match_pattern("src/[ab].py", "src/b.py"))
        self.assertFalse(match_pattern("src/[ab].py", "src/c.py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_pattern("src/**/a.py", "lib/x/a.py"))

    def test_trailing_recursive_matches_subtree(self) -> None:
        self.assertTrue(match_pattern("tests/**", "tests/a/b.py"))
        self.assertTrue(match_pattern("tests/**", "tests"))
        self.assertFalse(match_pattern("tests/**", "testsx/a.py"))

    def test_root_pattern_matches_everything(self) -> None:
        self.assertTrue(match_pattern(".", "a/b/c.py"))
        self.assertTrue(match_pattern(".", "README.md"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(match_pattern("src/a/b.py", "src/a"))

    def test_path_longer_than_pattern_does_not_match(self) -> None:
        self.assertFalse(match_pattern("src", "src/a.py"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("src/*.PY", "src/a.py"))

    def test_malformed_path_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("src/*", "../src/a.py")

    def test_malformed_pattern_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("../*", "src/a.py")


class TestPathAllowlist(unittest.TestCase):
    def test_default_allowlist_allows_nothing(self) -> None:
        allowlist = PathAllowlist()
        self.assertFalse(allowlist.is_allowed("a.py"))
        decision = allowlist.decide("a.py")
        self.assertEqual(decision, PathDecision("a.py", False, "not matched by any allow pattern"))

    def test_allow_pattern_grants_matching_path(self) -> None:
        allowlist = PathAllowlist(allow=("src/**",))
        self.assertTrue(allowlist.is_allowed("src/pkg/a.py"))
        self.assertEqual(allowlist.decide("src/pkg/a.py").reason, "allowed by src/**")

    def test_unmatched_path_is_not_allowed(self) -> None:
        allowlist = PathAllowlist(allow=("src/**",))
        self.assertFalse(allowlist.is_allowed("docs/a.md"))

    def test_deny_overrides_allow(self) -> None:
        allowlist = PathAllowlist(allow=("src/**",), deny=("src/secret/**",))
        self.assertTrue(allowlist.is_allowed("src/a.py"))
        self.assertFalse(allowlist.is_allowed("src/secret/key.pem"))
        self.assertEqual(allowlist.decide("src/secret/key.pem").reason, "denied by src/secret/**")

    def test_deny_without_allow_denies(self) -> None:
        allowlist = PathAllowlist(deny=("**/*.pem",))
        self.assertFalse(allowlist.is_allowed("keys/a.pem"))
        self.assertFalse(allowlist.is_allowed("a.py"))

    def test_multiple_allow_patterns_report_first_sorted(self) -> None:
        allowlist = PathAllowlist(allow=("z/**", "a/**", "**"))
        self.assertEqual(allowlist.decide("a/x").reason, "allowed by **")
        self.assertEqual(PathAllowlist(allow=("z/**", "a/**")).decide("a/x").reason, "allowed by a/**")

    def test_patterns_are_normalized_deduplicated_and_sorted(self) -> None:
        allowlist = PathAllowlist(allow=("./b/*", "b//*", "a/*"), deny=("./x", "x"))
        self.assertEqual(allowlist.allow, ("a/*", "b/*"))
        self.assertEqual(allowlist.deny, ("x",))

    def test_allowlist_is_frozen(self) -> None:
        allowlist = PathAllowlist(allow=("a",))
        with self.assertRaises(AttributeError):
            allowlist.allow = ("b",)  # type: ignore[misc]

    def test_allowlist_equality_uses_normalized_patterns(self) -> None:
        self.assertEqual(PathAllowlist(allow=("./a",)), PathAllowlist(allow=("a",)))

    def test_root_allow_pattern_allows_everything(self) -> None:
        self.assertTrue(PathAllowlist(allow=(".",)).is_allowed("deep/tree/file.txt"))

    def test_decide_normalizes_path(self) -> None:
        allowlist = PathAllowlist(allow=("src/*.py",))
        self.assertEqual(allowlist.decide("./src//a.py").path, "src/a.py")

    def test_decide_rejects_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            PathAllowlist(allow=("**",)).decide("src/../../etc")

    def test_allow_must_be_tuple_of_strings(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a tuple"):
            PathAllowlist(allow="src/*")  # type: ignore[arg-type]

    def test_allow_must_not_be_non_iterable(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a tuple"):
            PathAllowlist(allow=5)  # type: ignore[arg-type]

    def test_deny_must_be_tuple_of_strings(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a tuple"):
            PathAllowlist(deny=b"x")  # type: ignore[arg-type]

    def test_malformed_allow_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a string"):
            PathAllowlist(allow=("ok", None))  # type: ignore[arg-type]

    def test_malformed_deny_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            PathAllowlist(deny=("/etc/*",))

    def test_empty_allow_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            PathAllowlist(allow=("",))


class TestPathDecision(unittest.TestCase):
    def test_rejects_non_bool_allowed(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allowed must be a bool"):
            PathDecision("a.py", 1, "reason")  # type: ignore[arg-type]

    def test_rejects_empty_reason(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "reason must be"):
            PathDecision("a.py", True, "")

    def test_rejects_unnormalized_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not normalized"):
            PathDecision("./a.py", True, "reason")

    def test_rejects_traversal_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            PathDecision("../a.py", True, "reason")


class TestEvaluatePaths(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(allow=("src/**", "tests/**"), deny=("src/secret/**",))

    def test_empty_input_yields_empty_tuple(self) -> None:
        self.assertEqual(evaluate_paths(self.allowlist, []), ())

    def test_empty_allowlist_denies_all(self) -> None:
        result = evaluate_paths(PathAllowlist(), ["a.py"])
        self.assertEqual(result, (PathDecision("a.py", False, "not matched by any allow pattern"),))

    def test_output_is_sorted_by_path(self) -> None:
        result = evaluate_paths(self.allowlist, ["tests/t.py", "docs/x.md", "src/a.py"])
        self.assertEqual([d.path for d in result], ["docs/x.md", "src/a.py", "tests/t.py"])

    def test_output_is_independent_of_input_order(self) -> None:
        first = evaluate_paths(self.allowlist, ["src/a.py", "docs/x.md"])
        second = evaluate_paths(self.allowlist, ["docs/x.md", "src/a.py"])
        self.assertEqual(first, second)

    def test_duplicates_after_normalization_collapse(self) -> None:
        result = evaluate_paths(self.allowlist, ["./src/a.py", "src//a.py", "src/a.py/"])
        self.assertEqual([d.path for d in result], ["src/a.py"])

    def test_mixed_decisions(self) -> None:
        result = evaluate_paths(self.allowlist, ["src/secret/k", "src/ok.py", "README.md"])
        self.assertEqual(
            [(d.path, d.allowed) for d in result],
            [("README.md", False), ("src/ok.py", True), ("src/secret/k", False)],
        )

    def test_accepts_generator_input(self) -> None:
        result = evaluate_paths(self.allowlist, (p for p in ["src/a.py"]))
        self.assertTrue(result[0].allowed)

    def test_string_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable of strings"):
            evaluate_paths(self.allowlist, "src/a.py")

    def test_non_iterable_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable of strings"):
            evaluate_paths(self.allowlist, 7)  # type: ignore[arg-type]

    def test_non_allowlist_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            evaluate_paths(("src/*",), ["src/a.py"])  # type: ignore[arg-type]

    def test_one_malformed_path_fails_whole_batch(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            evaluate_paths(self.allowlist, ["src/a.py", "../etc/passwd"])

    def test_double_slash_record_is_rejected_as_absolute(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_repo_path("//")

    def test_non_string_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "path must be a string"):
            evaluate_paths(self.allowlist, ["src/a.py", None])  # type: ignore[list-item]

    def test_absolute_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            evaluate_paths(self.allowlist, ["/src/a.py"])


if __name__ == "__main__":
    unittest.main()
