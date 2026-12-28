"""Deterministic unit tests for repo_ready.d28a_path_allowlist_054."""

from __future__ import annotations

import unittest

from repo_ready.d28a_path_allowlist_054 import (
    PathAllowlist,
    PathAllowlistError,
    PathDecision,
    filter_paths,
    match_pattern,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_strips_dot_and_redundant_separators(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py"), "src/pkg/a.py")

    def test_drops_trailing_slash(self) -> None:
        self.assertEqual(normalize_path("src/pkg/"), "src/pkg")

    def test_plain_path_unchanged(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_dotfile_is_not_treated_as_current_dir(self) -> None:
        self.assertEqual(normalize_path(".github/workflows/ci.yml"), ".github/workflows/ci.yml")

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                    normalize_path(value)  # type: ignore[arg-type]

    def test_rejects_empty_and_whitespace(self) -> None:
        for value in ("", "   ", "\t"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
                    normalize_path(value)

    def test_rejects_only_current_directory(self) -> None:
        for value in (".", "./", "././"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "at least one path segment"):
                    normalize_path(value)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
            normalize_path("/etc/passwd")

    def test_rejects_drive_letter(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_path("C:/repo/a.py")

    def test_rejects_backslash(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "backslashes"):
            normalize_path("src\\a.py")

    def test_rejects_nul_byte(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_path("src/a\x00.py")

    def test_rejects_parent_traversal(self) -> None:
        for value in ("..", "../etc/passwd", "src/../../x", "src/pkg/.."):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, r"'\.\.'"):
                    normalize_path(value)

    def test_rejects_glob_characters_in_path(self) -> None:
        for value in ("src/*.py", "a?.txt", "x/[ab].py"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "glob characters"):
                    normalize_path(value)

    def test_error_message_names_offending_value(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'src/../x'"):
            normalize_path("src/../x")

    def test_is_idempotent(self) -> None:
        once = normalize_path("./a//b/./c/")
        self.assertEqual(normalize_path(once), once)


class TestNormalizePattern(unittest.TestCase):
    def test_allows_glob_characters(self) -> None:
        self.assertEqual(normalize_pattern("./src/**/*.py"), "src/**/*.py")

    def test_still_rejects_traversal_and_absolute(self) -> None:
        with self.assertRaises(PathAllowlistError):
            normalize_pattern("../**")
        with self.assertRaises(PathAllowlistError):
            normalize_pattern("/src/*")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a string"):
            normalize_pattern(7)  # type: ignore[arg-type]

    def test_error_says_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a non-empty"):
            normalize_pattern("")


class TestMatchPattern(unittest.TestCase):
    def test_exact_match(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))

    def test_exact_match_requires_whole_path(self) -> None:
        self.assertFalse(match_pattern("src", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_question_mark_matches_one_character_in_segment(self) -> None:
        self.assertTrue(match_pattern("a?.txt", "ab.txt"))
        self.assertFalse(match_pattern("a?.txt", "a/.txt"))
        self.assertFalse(match_pattern("a?.txt", "abc.txt"))

    def test_character_class(self) -> None:
        self.assertTrue(match_pattern("x/[ab].py", "x/a.py"))
        self.assertFalse(match_pattern("x/[ab].py", "x/c.py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(match_pattern("src/**", "src"))
        self.assertTrue(match_pattern("src/**/a.py", "src/a.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(match_pattern("src/**", "src/a/b/c.py"))
        self.assertTrue(match_pattern("**/*.py", "a/b/c.py"))
        self.assertTrue(match_pattern("**/*.py", "c.py"))

    def test_recursive_in_middle(self) -> None:
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_z.py"))
        self.assertFalse(match_pattern("src/**/test_*.py", "docs/x/test_z.py"))

    def test_double_star_inside_segment_is_plain_star(self) -> None:
        # "a**" is not the recursive token; it behaves as "*" within one segment.
        self.assertTrue(match_pattern("a**", "abc"))
        self.assertFalse(match_pattern("a**", "a/bc"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("src/*.PY", "src/a.py"))
        self.assertFalse(match_pattern("SRC/*.py", "src/a.py"))

    def test_star_matches_dotfiles(self) -> None:
        self.assertTrue(match_pattern("*", ".env"))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("../*", "a.py")
        with self.assertRaises(PathAllowlistError):
            match_pattern("*.py", "../a.py")


class TestPathAllowlistConstruction(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        allowlist = PathAllowlist()
        self.assertEqual(allowlist.allow, ())
        self.assertEqual(allowlist.deny, ())

    def test_patterns_sorted_and_deduplicated(self) -> None:
        allowlist = PathAllowlist(allow=("src/**", "./docs/*", "src/**"), deny=("b", "a"))
        self.assertEqual(allowlist.allow, ("docs/*", "src/**"))
        self.assertEqual(allowlist.deny, ("a", "b"))

    def test_order_of_input_does_not_change_equality(self) -> None:
        self.assertEqual(PathAllowlist(allow=("b", "a")), PathAllowlist(allow=("a", "b")))

    def test_accepts_any_iterable(self) -> None:
        allowlist = PathAllowlist(allow=iter(["a", "b"]))  # type: ignore[arg-type]
        self.assertEqual(allowlist.allow, ("a", "b"))

    def test_rejects_string_as_allow(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            PathAllowlist(allow="src/**")  # type: ignore[arg-type]

    def test_rejects_string_as_deny(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a sequence"):
            PathAllowlist(deny="secret")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            PathAllowlist(allow=42)  # type: ignore[arg-type]

    def test_rejects_malformed_pattern_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a string"):
            PathAllowlist(allow=("ok", None))  # type: ignore[arg-type]

    def test_rejects_traversal_pattern_entry(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "'\\.\\.'"):
            PathAllowlist(deny=("../secret",))

    def test_is_frozen(self) -> None:
        allowlist = PathAllowlist(allow=("a",))
        with self.assertRaises(AttributeError):
            allowlist.allow = ("b",)  # type: ignore[misc]


class TestPathAllowlistDecisions(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(
            allow=("src/**", "docs/*.md"),
            deny=("src/secrets/**", "**/*.pem"),
        )

    def test_allowed_by_allow_pattern(self) -> None:
        decision = self.allowlist.decide("src/pkg/mod.py")
        self.assertEqual(decision, PathDecision("src/pkg/mod.py", True, "src/**", None))
        self.assertTrue(self.allowlist.is_allowed("src/pkg/mod.py"))

    def test_deny_overrides_allow(self) -> None:
        decision = self.allowlist.decide("src/secrets/key.txt")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_deny, "src/secrets/**")
        self.assertIsNone(decision.matched_allow)

    def test_deny_glob_applies_outside_allow_scope(self) -> None:
        decision = self.allowlist.decide("docs/cert.pem")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_deny, "**/*.pem")

    def test_path_not_covered_by_any_allow(self) -> None:
        decision = self.allowlist.decide("README.md")
        self.assertEqual(decision, PathDecision("README.md", False, None, None))

    def test_single_star_allow_does_not_cover_subdirectory(self) -> None:
        self.assertTrue(self.allowlist.is_allowed("docs/guide.md"))
        self.assertFalse(self.allowlist.is_allowed("docs/sub/guide.md"))

    def test_decision_uses_normalized_path(self) -> None:
        decision = self.allowlist.decide("./src//pkg/./mod.py")
        self.assertEqual(decision.path, "src/pkg/mod.py")
        self.assertTrue(decision.allowed)

    def test_empty_allow_denies_everything(self) -> None:
        self.assertFalse(PathAllowlist().is_allowed("a.py"))

    def test_empty_deny_has_no_effect(self) -> None:
        self.assertTrue(PathAllowlist(allow=("*",)).is_allowed("a.py"))

    def test_matched_allow_is_first_in_sorted_order(self) -> None:
        allowlist = PathAllowlist(allow=("src/*.py", "src/**"))
        # Sorted order: "src/**" < "src/*.py" ('*' sorts before '.'), so that is reported.
        self.assertEqual(allowlist.decide("src/a.py").matched_allow, "src/**")

    def test_decide_rejects_traversal(self) -> None:
        with self.assertRaises(PathAllowlistError):
            self.allowlist.decide("src/../../etc/passwd")

    def test_decide_rejects_absolute(self) -> None:
        with self.assertRaises(PathAllowlistError):
            self.allowlist.is_allowed("/src/a.py")

    def test_decide_rejects_glob_input(self) -> None:
        with self.assertRaises(PathAllowlistError):
            self.allowlist.is_allowed("src/*")

    def test_case_sensitive_decisions(self) -> None:
        self.assertFalse(self.allowlist.is_allowed("SRC/pkg/mod.py"))


class TestPathDecisionValidation(unittest.TestCase):
    def test_allowed_with_deny_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "denied path cannot be allowed"):
            PathDecision("a", True, "a", "a")

    def test_allowed_without_allow_pattern_is_rejected(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must record the matching allow"):
            PathDecision("a", True, None, None)


class TestFilterPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = PathAllowlist(allow=("src/**",), deny=("src/private/**",))

    def test_returns_sorted_allowed_paths(self) -> None:
        result = filter_paths(
            ["src/b.py", "README.md", "src/a.py", "src/private/k.py"],
            self.allowlist,
        )
        self.assertEqual(result, ("src/a.py", "src/b.py"))

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        paths = ["src/z.py", "src/a.py", "src/m/n.py"]
        self.assertEqual(
            filter_paths(paths, self.allowlist),
            filter_paths(list(reversed(paths)), self.allowlist),
        )

    def test_deduplicates_after_normalization(self) -> None:
        result = filter_paths(["src/a.py", "./src//a.py", "src/a.py/"], self.allowlist)
        self.assertEqual(result, ("src/a.py",))

    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(filter_paths([], self.allowlist), ())

    def test_no_allowed_paths_gives_empty_tuple(self) -> None:
        self.assertEqual(filter_paths(["README.md"], self.allowlist), ())

    def test_accepts_generator(self) -> None:
        result = filter_paths((p for p in ["src/a.py"]), self.allowlist)
        self.assertEqual(result, ("src/a.py",))

    def test_malformed_record_raises_instead_of_dropping(self) -> None:
        with self.assertRaises(PathAllowlistError):
            filter_paths(["src/a.py", "../src/b.py"], self.allowlist)

    def test_non_string_record_raises(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "path must be a string"):
            filter_paths(["src/a.py", 5], self.allowlist)  # type: ignore[list-item]

    def test_rejects_bare_string_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a string"):
            filter_paths("src/a.py", self.allowlist)

    def test_rejects_non_iterable_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable of strings"):
            filter_paths(12, self.allowlist)  # type: ignore[arg-type]

    def test_rejects_wrong_allowlist_type(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "PathAllowlist instance"):
            filter_paths(["a"], ["src/**"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
