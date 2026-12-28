import unittest

from repo_ready.d28a_path_allowlist_044 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    allowlist_from_mapping,
    evaluate_path,
    filter_paths,
    match_pattern,
    normalize_pattern,
    normalize_repo_path,
)


class TestNormalizeRepoPath(unittest.TestCase):
    def test_plain_path_is_unchanged(self) -> None:
        self.assertEqual(normalize_repo_path("src/app/main.py"), "src/app/main.py")

    def test_dot_and_empty_segments_are_dropped(self) -> None:
        self.assertEqual(normalize_repo_path("./src//app/./main.py"), "src/app/main.py")

    def test_trailing_slash_is_dropped(self) -> None:
        self.assertEqual(normalize_repo_path("src/app/"), "src/app")

    def test_single_segment_is_accepted(self) -> None:
        self.assertEqual(normalize_repo_path("README.md"), "README.md")

    def test_dot_names_inside_segments_are_kept(self) -> None:
        self.assertEqual(normalize_repo_path("..hidden/.env"), "..hidden/.env")
        self.assertEqual(normalize_repo_path("a/b..c"), "a/b..c")

    def test_non_string_is_rejected(self) -> None:
        for bad in (None, 3, b"src/a.py", ["src/a.py"]):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "must be a str"):
                normalize_repo_path(bad)

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
            normalize_repo_path("")

    def test_only_dot_segments_is_rejected(self) -> None:
        for bad in (".", "./", "./.", "./././"):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "does not name"):
                normalize_repo_path(bad)

    def test_parent_traversal_is_rejected(self) -> None:
        for bad in ("..", "../etc/passwd", "src/../../x", "src/a/.."):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "traversal"):
                normalize_repo_path(bad)

    def test_absolute_path_is_rejected(self) -> None:
        for bad in ("/etc/passwd", "/", "//"):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "not absolute"):
                normalize_repo_path(bad)

    def test_backslash_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "backslashes"):
            normalize_repo_path("src\\app\\main.py")

    def test_windows_drive_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive-qualified"):
            normalize_repo_path("C:/repo/a.py")

    def test_nul_byte_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_repo_path("src/a\x00.py")

    def test_glob_characters_are_rejected_in_paths(self) -> None:
        for bad in ("src/*.py", "src/a?.py", "src/[ab].py"):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "glob characters"):
                normalize_repo_path(bad)


class TestNormalizePattern(unittest.TestCase):
    def test_glob_characters_are_kept(self) -> None:
        self.assertEqual(normalize_pattern("src/**/*.py"), "src/**/*.py")
        self.assertEqual(normalize_pattern("tests/test_[ab]?.py"), "tests/test_[ab]?.py")

    def test_pattern_is_normalized(self) -> None:
        self.assertEqual(normalize_pattern("./src//*.py"), "src/*.py")

    def test_pattern_rejects_traversal_and_absolute(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            normalize_pattern("../*")
        with self.assertRaisesRegex(PathAllowlistError, "not absolute"):
            normalize_pattern("/src/*")

    def test_pattern_rejects_non_string_empty_and_dot_only(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            normalize_pattern(None)
        with self.assertRaisesRegex(PathAllowlistError, "pattern must not be empty"):
            normalize_pattern("")
        with self.assertRaisesRegex(PathAllowlistError, "does not name"):
            normalize_pattern("./")

    def test_pattern_rejects_backslash_and_nul(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "backslashes"):
            normalize_pattern("src\\*.py")
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_pattern("src/*\x00")


class TestMatchPattern(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src/b.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_pattern("src/?.py", "src/a.py"))
        self.assertFalse(match_pattern("src/?.py", "src/ab.py"))
        self.assertFalse(match_pattern("src/?.py", "src/.py"))

    def test_character_class(self) -> None:
        self.assertTrue(match_pattern("t/test_[ab].py", "t/test_b.py"))
        self.assertFalse(match_pattern("t/test_[ab].py", "t/test_c.py"))

    def test_double_star_matches_zero_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/a.py"))

    def test_double_star_matches_many_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/a.py", "src/x/y/z/a.py"))
        self.assertFalse(match_pattern("src/**/a.py", "lib/x/a.py"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/**", "docs"))
        self.assertFalse(match_pattern("docs/**", "other/a.md"))

    def test_double_star_with_empty_path_segment_list(self) -> None:
        self.assertFalse(match_pattern("docs/**/x", "docs"))

    def test_leading_double_star(self) -> None:
        self.assertTrue(match_pattern("**/conftest.py", "conftest.py"))
        self.assertTrue(match_pattern("**/conftest.py", "a/b/conftest.py"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(match_pattern("src/a/b.py", "src/a.py"))

    def test_path_longer_than_pattern_does_not_match(self) -> None:
        self.assertFalse(match_pattern("src/*", "src/a/b"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("SRC/*.py", "src/a.py"))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("src/*", "../x")
        with self.assertRaises(PathAllowlistError):
            match_pattern("../*", "src/x")


class TestPathAllowlist(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        allowlist = PathAllowlist()
        self.assertEqual(allowlist.allow, ())
        self.assertEqual(allowlist.deny, ())

    def test_patterns_are_normalized_sorted_and_deduplicated(self) -> None:
        allowlist = PathAllowlist(allow=("src/*.py", "./src/*.py", "docs/**"))
        self.assertEqual(allowlist.allow, ("docs/**", "src/*.py"))

    def test_accepts_any_iterable(self) -> None:
        allowlist = PathAllowlist(allow=(p for p in ["a/*"]))
        self.assertEqual(allowlist.allow, ("a/*",))

    def test_bare_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "sequence of patterns"):
            PathAllowlist(allow="src/*.py")  # type: ignore[arg-type]

    def test_non_iterable_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "sequence of patterns"):
            PathAllowlist(deny=5)  # type: ignore[arg-type]

    def test_invalid_entry_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            PathAllowlist(allow=(1,))  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            PathAllowlist(deny=("../x",))

    def test_is_immutable(self) -> None:
        allowlist = PathAllowlist(allow=("a/*",))
        with self.assertRaises(AttributeError):
            allowlist.allow = ("b/*",)  # type: ignore[misc]


class TestEvaluatePath(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(
            allow=("src/**", "tests/test_*.py"),
            deny=("src/secrets/**", "**/*.pem"),
        )

    def test_allowed_path_reports_matching_pattern(self) -> None:
        decision = evaluate_path("src/app/main.py", self.allowlist)
        self.assertEqual(decision, PathDecision("src/app/main.py", True, "allowed", ("src/**",)))

    def test_path_is_normalized_in_decision(self) -> None:
        decision = evaluate_path("./tests//test_x.py", self.allowlist)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.path, "tests/test_x.py")

    def test_path_outside_allowlist_is_not_allowed(self) -> None:
        decision = evaluate_path("docs/readme.md", self.allowlist)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "not allowed")
        self.assertEqual(decision.matched_patterns, ())

    def test_deny_overrides_allow(self) -> None:
        decision = evaluate_path("src/secrets/key.txt", self.allowlist)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied")
        self.assertEqual(decision.matched_patterns, ("src/secrets/**",))

    def test_deny_applies_even_outside_allow(self) -> None:
        decision = evaluate_path("certs/server.pem", self.allowlist)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied")

    def test_empty_allowlist_allows_nothing(self) -> None:
        decision = evaluate_path("a.py", PathAllowlist())
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "no allow patterns")

    def test_deny_only_allowlist_still_allows_nothing_else(self) -> None:
        allowlist = PathAllowlist(deny=("x/**",))
        self.assertFalse(evaluate_path("a.py", allowlist).allowed)
        self.assertEqual(evaluate_path("a.py", allowlist).reason, "no allow patterns")

    def test_malformed_path_raises(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_path("../../etc/passwd", self.allowlist)
        with self.assertRaises(PathAllowlistError):
            evaluate_path("/abs/path", self.allowlist)

    def test_non_allowlist_argument_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a PathAllowlist"):
            evaluate_path("a.py", {"allow": ["*"]})  # type: ignore[arg-type]


class TestFilterPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(allow=("src/**",), deny=("src/gen/**",))

    def test_returns_sorted_permitted_paths(self) -> None:
        result = filter_paths(
            ["src/z.py", "docs/a.md", "src/a.py", "src/gen/x.py"], self.allowlist
        )
        self.assertEqual(result, ("src/a.py", "src/z.py"))

    def test_output_is_independent_of_input_order(self) -> None:
        forward = filter_paths(["src/a.py", "src/b.py"], self.allowlist)
        backward = filter_paths(["src/b.py", "src/a.py"], self.allowlist)
        self.assertEqual(forward, backward)

    def test_duplicates_and_equivalent_spellings_collapse(self) -> None:
        result = filter_paths(["src/a.py", "./src/a.py", "src//a.py"], self.allowlist)
        self.assertEqual(result, ("src/a.py",))

    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(filter_paths([], self.allowlist), ())

    def test_empty_allowlist_gives_empty_tuple(self) -> None:
        self.assertEqual(filter_paths(["a.py"], PathAllowlist()), ())

    def test_bare_string_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            filter_paths("src/a.py", self.allowlist)

    def test_non_iterable_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable"):
            filter_paths(None, self.allowlist)  # type: ignore[arg-type]

    def test_one_malformed_entry_fails_whole_call(self) -> None:
        with self.assertRaises(PathAllowlistError):
            filter_paths(["src/a.py", "../escape.py"], self.allowlist)

    def test_generator_input_is_accepted(self) -> None:
        result = filter_paths((p for p in ["src/b.py", "src/a.py"]), self.allowlist)
        self.assertEqual(result, ("src/a.py", "src/b.py"))


class TestAllowlistFromMapping(unittest.TestCase):
    def test_full_record(self) -> None:
        allowlist = allowlist_from_mapping({"allow": ["src/**"], "deny": ["src/gen/**"]})
        self.assertEqual(allowlist, PathAllowlist(allow=("src/**",), deny=("src/gen/**",)))

    def test_missing_keys_default_to_empty(self) -> None:
        self.assertEqual(allowlist_from_mapping({}), PathAllowlist())
        self.assertEqual(allowlist_from_mapping({"allow": ["a/*"]}), PathAllowlist(allow=("a/*",)))

    def test_tuple_values_are_accepted(self) -> None:
        allowlist = allowlist_from_mapping({"allow": ("a/*",)})
        self.assertEqual(allowlist.allow, ("a/*",))

    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, ["allow"], "allow"):
            with self.subTest(value=bad), self.assertRaisesRegex(PathAllowlistError, "must be a mapping"):
                allowlist_from_mapping(bad)

    def test_unknown_keys_are_rejected_in_sorted_order(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "unknown allowlist record keys: extra, typo"):
            allowlist_from_mapping({"typo": [], "extra": [], "allow": []})

    def test_non_list_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a list"):
            allowlist_from_mapping({"allow": "src/*"})
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a list"):
            allowlist_from_mapping({"deny": None})

    def test_malformed_pattern_in_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            allowlist_from_mapping({"allow": [42]})
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            allowlist_from_mapping({"deny": ["../secret"]})


if __name__ == "__main__":
    unittest.main()
