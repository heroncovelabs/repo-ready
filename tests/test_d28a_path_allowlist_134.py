import unittest

from repo_ready.d28a_path_allowlist_134 import (
    PathAllowlistError,
    PathPolicy,
    filter_paths,
    glob_match,
    is_path_allowed,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_strips_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/a.py"), "src/pkg/a.py")

    def test_trailing_slash_is_dropped(self) -> None:
        self.assertEqual(normalize_path("src/pkg/"), "src/pkg")

    def test_single_segment_is_accepted(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_dot_dot_inside_name_is_not_traversal(self) -> None:
        self.assertEqual(normalize_path("src/a..b.py"), "src/a..b.py")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be a str, got int"):
            normalize_path(5)  # type: ignore[arg-type]

    def test_rejects_empty_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            normalize_path("")

    def test_rejects_whitespace_only(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            normalize_path("   ")

    def test_rejects_only_dot_segments(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "no path segments"):
            normalize_path("./.")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            normalize_path("/etc/passwd")

    def test_rejects_windows_drive_prefix(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive prefix"):
            normalize_path("C:/repo/a.py")

    def test_rejects_backslash(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "backslash"):
            normalize_path("src\\a.py")

    def test_rejects_nul_character(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_path("src/a\x00.py")

    def test_rejects_leading_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_path("../secret")

    def test_rejects_embedded_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_path("src/../../etc")

    def test_rejects_bare_dot_dot(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_path("..")


class TestNormalizePattern(unittest.TestCase):
    def test_keeps_glob_characters(self) -> None:
        self.assertEqual(normalize_pattern("./src/**/*.py"), "src/**/*.py")

    def test_dot_alone_is_not_a_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "no path segments"):
            normalize_pattern(".")

    def test_rejects_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            normalize_pattern("src/../*")

    def test_rejects_absolute(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            normalize_pattern("/src/*")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            normalize_pattern(None)  # type: ignore[arg-type]


class TestGlobMatch(unittest.TestCase):
    def test_literal_match(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))

    def test_literal_mismatch(self) -> None:
        self.assertFalse(glob_match("src/a.py", "src/b.py"))

    def test_star_matches_within_one_segment(self) -> None:
        self.assertTrue(glob_match("src/*.py", "src/a.py"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_match("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(glob_match("src/?.py", "src/a.py"))
        self.assertFalse(glob_match("src/?.py", "src/ab.py"))

    def test_question_mark_does_not_match_slash(self) -> None:
        self.assertFalse(glob_match("src?pkg/a.py", "src/pkg/a.py"))

    def test_character_class(self) -> None:
        self.assertTrue(glob_match("src/[ab].py", "src/b.py"))
        self.assertFalse(glob_match("src/[ab].py", "src/c.py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/z/a.py"))

    def test_recursive_subtree(self) -> None:
        self.assertTrue(glob_match("src/**", "src/pkg/a.py"))
        self.assertTrue(glob_match("src/**", "src"))

    def test_recursive_alone_matches_everything(self) -> None:
        self.assertTrue(glob_match("**", "a/b/c.txt"))

    def test_recursive_does_not_match_other_prefix(self) -> None:
        self.assertFalse(glob_match("src/**", "tests/a.py"))

    def test_pattern_longer_than_path_does_not_match(self) -> None:
        self.assertFalse(glob_match("src/pkg/a.py", "src/pkg"))

    def test_path_longer_than_pattern_does_not_match(self) -> None:
        self.assertFalse(glob_match("src/*", "src/pkg/a.py"))

    def test_segment_glob_with_recursive_in_middle(self) -> None:
        self.assertTrue(glob_match("a/**/c/**/*.md", "a/b/c/d/e/x.md"))
        self.assertFalse(glob_match("a/**/c/**/*.md", "a/b/d/x.md"))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(glob_match("src/A.py", "src/a.py"))

    def test_normalizes_both_sides(self) -> None:
        self.assertTrue(glob_match("./src/*.py", "src//a.py"))

    def test_rejects_malformed_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            glob_match("src/*", "src/../a.py")

    def test_rejects_malformed_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            glob_match("/src/*", "src/a.py")


class TestIsPathAllowed(unittest.TestCase):
    def test_allowed_by_single_pattern(self) -> None:
        self.assertTrue(is_path_allowed("src/a.py", ["src/*.py"]))

    def test_not_allowed_when_no_pattern_matches(self) -> None:
        self.assertFalse(is_path_allowed("docs/a.md", ["src/**"]))

    def test_empty_allow_allows_nothing(self) -> None:
        self.assertFalse(is_path_allowed("src/a.py", []))

    def test_any_allow_pattern_is_enough(self) -> None:
        self.assertTrue(is_path_allowed("docs/a.md", ["src/**", "docs/*.md"]))

    def test_deny_overrides_allow(self) -> None:
        self.assertFalse(is_path_allowed("src/secret.py", ["src/**"], ["src/secret.py"]))

    def test_deny_only_affects_matching_paths(self) -> None:
        self.assertTrue(is_path_allowed("src/ok.py", ["src/**"], ["src/secret.py"]))

    def test_deny_without_allow_is_not_allowed(self) -> None:
        self.assertFalse(is_path_allowed("src/a.py", [], ["src/**"]))

    def test_deny_recursive_subtree(self) -> None:
        self.assertFalse(is_path_allowed("src/gen/x/y.py", ["src/**"], ["src/gen/**"]))

    def test_accepts_tuple_and_generator_inputs(self) -> None:
        self.assertTrue(is_path_allowed("src/a.py", (p for p in ["src/**"])))

    def test_rejects_bare_string_as_allow(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single str"):
            is_path_allowed("src/a.py", "src/**")

    def test_rejects_bare_string_as_deny(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single str"):
            is_path_allowed("src/a.py", ["src/**"], "src/a.py")

    def test_rejects_non_iterable_allow(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            is_path_allowed("src/a.py", 42)  # type: ignore[arg-type]

    def test_rejects_non_string_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            is_path_allowed("src/a.py", ["src/**", 3])  # type: ignore[list-item]

    def test_rejects_traversing_allow_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            is_path_allowed("src/a.py", ["../**"])

    def test_rejects_malformed_deny_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            is_path_allowed("src/a.py", ["src/**"], ["/etc"])

    def test_rejects_traversing_candidate_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            is_path_allowed("src/../../x", ["**"])

    def test_empty_string_pattern_is_rejected_not_ignored(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            is_path_allowed("src/a.py", ["src/**", ""])

    def test_duplicate_patterns_are_harmless(self) -> None:
        self.assertTrue(is_path_allowed("src/a.py", ["src/**", "./src/**"]))


class TestFilterPaths(unittest.TestCase):
    def test_empty_input_gives_empty_output(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), ())

    def test_empty_allow_gives_empty_output(self) -> None:
        self.assertEqual(filter_paths(["a.py"], []), ())

    def test_output_is_sorted_and_deduplicated(self) -> None:
        result = filter_paths(["src/b.py", "./src/a.py", "src/a.py", "src//b.py"], ["src/*.py"])
        self.assertEqual(result, ("src/a.py", "src/b.py"))

    def test_deny_removes_paths(self) -> None:
        result = filter_paths(["src/a.py", "src/b.py"], ["src/**"], ["src/b.py"])
        self.assertEqual(result, ("src/a.py",))

    def test_unmatched_paths_are_dropped(self) -> None:
        result = filter_paths(["docs/a.md", "src/a.py"], ["src/**"])
        self.assertEqual(result, ("src/a.py",))

    def test_accepts_generator_of_paths(self) -> None:
        result = filter_paths((p for p in ["b", "a"]), ["*"])
        self.assertEqual(result, ("a", "b"))

    def test_rejects_bare_string_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single str"):
            filter_paths("src/a.py", ["**"])

    def test_malformed_path_raises_instead_of_dropping(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            filter_paths(["src/a.py", "../x"], ["**"])

    def test_non_string_path_raises(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "path must be a str"):
            filter_paths([None], ["**"])  # type: ignore[list-item]

    def test_output_is_deterministic_across_input_orders(self) -> None:
        a = filter_paths(["z.py", "a.py", "m.py"], ["*.py"])
        b = filter_paths(["m.py", "z.py", "a.py"], ["*.py"])
        self.assertEqual(a, b)
        self.assertEqual(a, ("a.py", "m.py", "z.py"))


class TestPathPolicy(unittest.TestCase):
    def test_defaults_allow_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual(policy.allow, ())
        self.assertEqual(policy.deny, ())
        self.assertFalse(policy.is_allowed("a.py"))

    def test_normalizes_and_sorts_patterns(self) -> None:
        policy = PathPolicy(allow=("src/**", "./docs/*.md", "src/**"), deny=("src/gen/**",))
        self.assertEqual(policy.allow, ("docs/*.md", "src/**"))
        self.assertEqual(policy.deny, ("src/gen/**",))

    def test_is_allowed_applies_deny(self) -> None:
        policy = PathPolicy(allow=("src/**",), deny=("src/gen/**",))
        self.assertTrue(policy.is_allowed("src/a.py"))
        self.assertFalse(policy.is_allowed("src/gen/a.py"))

    def test_is_frozen(self) -> None:
        policy = PathPolicy(allow=("src/**",))
        with self.assertRaises(AttributeError):
            policy.allow = ("x",)  # type: ignore[misc]

    def test_rejects_bare_string_allow(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            PathPolicy(allow="src/**")  # type: ignore[arg-type]

    def test_rejects_non_iterable_deny(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a sequence"):
            PathPolicy(deny=None)  # type: ignore[arg-type]

    def test_rejects_absolute_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "is absolute"):
            PathPolicy(allow=("/src/**",))

    def test_rejects_traversing_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'..' traversal"):
            PathPolicy(deny=("src/../x",))

    def test_rejects_non_string_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a str"):
            PathPolicy(allow=(1,))  # type: ignore[arg-type]


class TestErrorType(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


if __name__ == "__main__":
    unittest.main()
