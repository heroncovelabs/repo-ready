import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_184 import (
    GlobPattern,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    PathReport,
    compile_pattern,
    evaluate_paths,
    normalize_repo_path,
)


class TestNormalizeRepoPath(unittest.TestCase):
    def test_converts_backslashes_and_drops_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_repo_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_repo_path("./src//pkg/./a.py"), "src/pkg/a.py")

    def test_strips_surrounding_whitespace(self) -> None:
        self.assertEqual(normalize_repo_path("  docs/x.md  "), "docs/x.md")

    def test_is_idempotent(self) -> None:
        once = normalize_repo_path("a\\b//./c")
        self.assertEqual(normalize_repo_path(once), once)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, b"src/a.py", ["src/a.py"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                normalize_repo_path(bad)  # type: ignore[arg-type]

    def test_rejects_empty_and_root_only(self) -> None:
        for bad in ("", "   ", ".", "./", "./.", "//"):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                normalize_repo_path(bad)

    def test_rejects_absolute_paths(self) -> None:
        for bad in ("/etc/passwd", "\\abs\\x", "//server/share"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "absolute"):
                normalize_repo_path(bad)

    def test_rejects_drive_letters(self) -> None:
        for bad in ("C:\\x", "c:/x", "D:rel"):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "drive"):
                normalize_repo_path(bad)

    def test_rejects_traversal_even_when_it_stays_inside_root(self) -> None:
        for bad in ("../x", "src/../../x", "src/../x", "a\\..\\b", "src/.."):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "traversal"):
                normalize_repo_path(bad)

    def test_rejects_nul_byte(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_repo_path("src/a\x00.py")

    def test_names_the_offending_value_in_errors(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'\.\./x'"):
            normalize_repo_path("../x")

    def test_error_type_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


class TestCompilePattern(unittest.TestCase):
    def test_normalizes_text_and_segments(self) -> None:
        pattern = compile_pattern("./src\\**//*.py")
        self.assertEqual(pattern.text, "src/**/*.py")
        self.assertEqual(pattern.segments, ("src", "**", "*.py"))

    def test_accepts_character_classes_and_question_marks(self) -> None:
        self.assertEqual(compile_pattern("tests/test_[ab]?.py").text, "tests/test_[ab]?.py")

    def test_rejects_invalid_patterns(self) -> None:
        for bad in ("", ".", "/abs/*", "C:/x", "../*", "src/../*", "a\x00b", None):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                compile_pattern(bad)  # type: ignore[arg-type]

    def test_pattern_error_message_labels_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "^pattern "):
            compile_pattern("")


class TestGlobCoverage(unittest.TestCase):
    def covers(self, pattern: str, path: str) -> bool:
        return compile_pattern(pattern).covers(path)

    def test_literal_entry_covers_itself_and_subtree(self) -> None:
        self.assertTrue(self.covers("src/pkg", "src/pkg"))
        self.assertTrue(self.covers("src/pkg", "src/pkg/a/b.py"))
        self.assertFalse(self.covers("src/pkg", "src/pkgx/a.py"))
        self.assertFalse(self.covers("src/pkg", "src"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(self.covers("src/*.py", "src/a.py"))
        self.assertFalse(self.covers("src/*.py", "src/pkg/a.py"))
        self.assertFalse(self.covers("src/*.py", "src/sub/a.txt"))
        self.assertTrue(self.covers("src/*", "src/sub/a.txt"))  # subtree of matched dir
        self.assertFalse(self.covers("*.py", "src/a.py"))

    def test_question_mark_matches_one_character_only(self) -> None:
        self.assertTrue(self.covers("docs/?.md", "docs/a.md"))
        self.assertFalse(self.covers("docs/?.md", "docs/ab.md"))

    def test_character_class(self) -> None:
        self.assertTrue(self.covers("tests/test_[ab].py", "tests/test_b.py"))
        self.assertFalse(self.covers("tests/test_[ab].py", "tests/test_c.py"))

    def test_recursive_matches_zero_segments(self) -> None:
        self.assertTrue(self.covers("src/**/x.py", "src/x.py"))

    def test_recursive_matches_many_segments(self) -> None:
        self.assertTrue(self.covers("src/**/x.py", "src/a/b/c/x.py"))
        self.assertFalse(self.covers("src/**/x.py", "other/a/x.py"))

    def test_recursive_alone_matches_everything(self) -> None:
        self.assertTrue(self.covers("**", "anything/at/all.txt"))

    def test_glob_segment_must_match_whole_segment(self) -> None:
        self.assertFalse(self.covers("src/a*", "src/b/c.py"))
        self.assertFalse(self.covers("src/a*", "src/bc.py"))
        # a matched file covers its subtree, so a.py/b.txt is under a.py
        self.assertTrue(self.covers("*.py", "a.py/b.txt"))

    def test_covers_rejects_malformed_path(self) -> None:
        with self.assertRaises(PathAllowlistError):
            compile_pattern("src").covers("../src/a.py")

    def test_hidden_files_match_star(self) -> None:
        self.assertTrue(self.covers("*", ".env"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(self.covers("SRC/*.py", "src/a.py"))


class TestPathPolicy(unittest.TestCase):
    def test_empty_policy_denies_everything(self) -> None:
        decision = PathPolicy().decide("src/a.py")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "no allow pattern matches")

    def test_allow_only(self) -> None:
        policy = PathPolicy.from_strings(allow=["src/**"])
        self.assertTrue(policy.decide("src/app/x.py").allowed)
        self.assertFalse(policy.decide("docs/x.md").allowed)

    def test_deny_overrides_allow(self) -> None:
        policy = PathPolicy.from_strings(allow=["src/**"], deny=["src/secrets"])
        decision = policy.decide("src/secrets/key.pem")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "denied by 'src/secrets'")
        self.assertTrue(policy.decide("src/app/key.py").allowed)

    def test_deny_without_allow_still_denies(self) -> None:
        policy = PathPolicy.from_strings(deny=["*.log"])
        self.assertFalse(policy.decide("build.log").allowed)
        self.assertFalse(policy.decide("build.txt").allowed)

    def test_allow_reason_names_pattern(self) -> None:
        decision = PathPolicy.from_strings(allow=["tests/*.py"]).decide("tests/t.py")
        self.assertEqual(decision, PathDecision("tests/t.py", True, "allowed by 'tests/*.py'"))

    def test_decide_normalizes_input_path(self) -> None:
        policy = PathPolicy.from_strings(allow=["src/*.py"])
        self.assertEqual(policy.decide(".\\src\\a.py").path, "src/a.py")
        self.assertTrue(policy.decide("./src//a.py").allowed)

    def test_decide_rejects_traversal(self) -> None:
        policy = PathPolicy.from_strings(allow=["**"])
        with self.assertRaises(PathAllowlistError):
            policy.decide("src/../../etc/passwd")

    def test_duplicates_are_collapsed_and_sorted(self) -> None:
        policy = PathPolicy.from_strings(allow=["b/**", "a/**", "b/**", "./a/**"])
        self.assertEqual([p.text for p in policy.allow], ["a/**", "b/**"])

    def test_policy_is_order_independent(self) -> None:
        one = PathPolicy.from_strings(allow=["a/**", "b/**"], deny=["a/x", "b/y"])
        two = PathPolicy.from_strings(allow=["b/**", "a/**"], deny=["b/y", "a/x"])
        self.assertEqual(one, two)

    def test_rejects_string_as_allow_or_deny(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable of pattern strings"):
            PathPolicy.from_strings(allow="src/**")
        with self.assertRaisesRegex(PathAllowlistError, "iterable of pattern strings"):
            PathPolicy.from_strings(deny=b"x")

    def test_rejects_non_iterable_allow_or_deny(self) -> None:
        with self.assertRaises(PathAllowlistError):
            PathPolicy.from_strings(allow=42)  # type: ignore[arg-type]

    def test_rejects_malformed_pattern_entries(self) -> None:
        with self.assertRaises(PathAllowlistError):
            PathPolicy.from_strings(allow=["src/**", ""])
        with self.assertRaises(PathAllowlistError):
            PathPolicy.from_strings(deny=["../x"])

    def test_direct_construction_rejects_raw_strings(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "GlobPattern"):
            PathPolicy(allow=("src/**",))  # type: ignore[arg-type]

    def test_direct_construction_rejects_non_sequence(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "sequence of patterns"):
            PathPolicy(allow=None)  # type: ignore[arg-type]

    def test_policy_is_frozen(self) -> None:
        policy = PathPolicy.from_strings(allow=["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.allow = ()  # type: ignore[misc]

    def test_glob_pattern_is_hashable_value(self) -> None:
        self.assertEqual(compile_pattern("a/b"), GlobPattern("a/b", ("a", "b")))
        self.assertEqual(len({compile_pattern("a/b"), compile_pattern("./a/b")}), 1)


class TestEvaluatePaths(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy.from_strings(
            allow=["src/**", "tests/test_*.py"], deny=["src/generated"]
        )

    def test_returns_sorted_allowed_and_denied(self) -> None:
        report = evaluate_paths(
            self.policy,
            ["tests/test_a.py", "src/b.py", "README.md", "src/generated/c.py"],
        )
        self.assertIsInstance(report, PathReport)
        self.assertEqual(report.allowed, ("src/b.py", "tests/test_a.py"))
        self.assertEqual(report.denied, ("README.md", "src/generated/c.py"))

    def test_decisions_are_sorted_by_path(self) -> None:
        report = evaluate_paths(self.policy, ["z.md", "a.md", "m.md"])
        self.assertEqual([d.path for d in report.decisions], ["a.md", "m.md", "z.md"])

    def test_duplicates_after_normalization_collapse(self) -> None:
        report = evaluate_paths(self.policy, ["src/a.py", "./src//a.py", "src\\a.py"])
        self.assertEqual(len(report.decisions), 1)

    def test_order_of_input_does_not_change_output(self) -> None:
        paths = ["src/x.py", "docs/a.md", "tests/test_q.py"]
        self.assertEqual(
            evaluate_paths(self.policy, paths),
            evaluate_paths(self.policy, list(reversed(paths))),
        )

    def test_empty_input_gives_empty_report(self) -> None:
        report = evaluate_paths(self.policy, [])
        self.assertEqual(report, PathReport(decisions=()))
        self.assertEqual(report.allowed, ())
        self.assertEqual(report.denied, ())

    def test_empty_policy_denies_all(self) -> None:
        report = evaluate_paths(PathPolicy(), ["a.py", "b.py"])
        self.assertEqual(report.allowed, ())
        self.assertEqual(report.denied, ("a.py", "b.py"))

    def test_one_malformed_path_fails_whole_batch(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_paths(self.policy, ["src/a.py", "../escape.py"])

    def test_malformed_record_types_are_rejected(self) -> None:
        for bad in (None, 7, ["src/a.py", None], ["src/a.py", b"src/b.py"]):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                evaluate_paths(self.policy, bad)  # type: ignore[arg-type]

    def test_bare_string_is_rejected_not_iterated(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "iterable of strings"):
            evaluate_paths(self.policy, "src/a.py")

    def test_policy_must_be_path_policy(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "PathPolicy"):
            evaluate_paths(["src/**"], ["src/a.py"])  # type: ignore[arg-type]

    def test_absolute_and_drive_paths_rejected(self) -> None:
        for bad in ("/etc/hosts", "C:\\Windows"):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                evaluate_paths(self.policy, [bad])

    def test_nul_byte_path_rejected(self) -> None:
        with self.assertRaises(PathAllowlistError):
            evaluate_paths(self.policy, ["src/a\x00.py"])

    def test_decision_ordering_is_deterministic_across_runs(self) -> None:
        first = evaluate_paths(self.policy, ["b", "a", "c"]).decisions
        second = evaluate_paths(self.policy, ["c", "b", "a"]).decisions
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
