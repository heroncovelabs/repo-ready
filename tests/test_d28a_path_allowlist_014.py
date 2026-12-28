import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_014 import (
    ALLOWED,
    DENIED,
    NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate,
    evaluate_all,
    filter_paths,
    is_allowed,
    match_pattern,
    normalize_path,
    normalize_pattern,
)


class NormalizePathTests(unittest.TestCase):
    def test_already_normal(self) -> None:
        self.assertEqual(normalize_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_collapses_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/./a.py/"), "src/pkg/a.py")

    def test_converts_backslashes(self) -> None:
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_dots_inside_names_are_kept(self) -> None:
        self.assertEqual(normalize_path("a/..b/c..."), "a/..b/c...")

    def test_rejects_traversal(self) -> None:
        for path in ("../a", "a/../b", "a/..", "a\\..\\b"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, r"'\.\.' traversal"):
                    normalize_path(path)

    def test_rejects_absolute(self) -> None:
        for path in ("/etc/passwd", "\\a\\b", "C:/x", "c:\\x", "D:x"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
                    normalize_path(path)

    def test_rejects_empty_and_blank(self) -> None:
        for path in ("", "   "):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, "non-empty string"):
                    normalize_path(path)

    def test_rejects_root_only(self) -> None:
        for path in (".", "./", ".//."):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, "does not name anything"):
                    normalize_path(path)

    def test_rejects_nul_byte(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL byte"):
            normalize_path("a\x00b")

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"a", ["a"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "path must be a string"):
                    normalize_path(value)  # type: ignore[arg-type]


class NormalizePatternTests(unittest.TestCase):
    def test_normalizes_like_paths(self) -> None:
        self.assertEqual(normalize_pattern("./src\\*.py"), "src/*.py")

    def test_collapses_repeated_recursive_segments(self) -> None:
        self.assertEqual(normalize_pattern("**/**/a/**/**"), "**/a/**")

    def test_errors_mention_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"^pattern '\.\./\*'"):
            normalize_pattern("../*")


class MatchPatternTests(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_pattern("src/a.py", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py", "src/b.py"))

    def test_star_does_not_cross_separator(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))
        self.assertFalse(match_pattern("*", "a/b"))

    def test_question_mark_and_class(self) -> None:
        self.assertTrue(match_pattern("a?.txt", "ab.txt"))
        self.assertFalse(match_pattern("a?.txt", "a/.txt"))
        self.assertTrue(match_pattern("[ab].md", "b.md"))
        self.assertFalse(match_pattern("[ab].md", "c.md"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(match_pattern("src/**/*.py", "src/a.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/x/y/a.py"))
        self.assertFalse(match_pattern("src/**/*.py", "lib/a.py"))
        self.assertTrue(match_pattern("**", "any/depth/file"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/**", "docs"))
        self.assertFalse(match_pattern("docs/**", "docsx/a.md"))
        self.assertTrue(match_pattern("**/test_*.py", "test_a.py"))

    def test_pattern_does_not_match_prefix_only(self) -> None:
        self.assertFalse(match_pattern("src", "src/a.py"))
        self.assertFalse(match_pattern("src/a.py/x", "src/a.py"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_pattern("*.PY", "a.py"))

    def test_inputs_are_normalized(self) -> None:
        self.assertTrue(match_pattern(".\\src\\*.py", "./src//a.py"))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("/abs/*", "a")
        with self.assertRaises(PathAllowlistError):
            match_pattern("*", "../a")


class PathPolicyTests(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        policy = PathPolicy()
        self.assertEqual(policy.allow, ())
        self.assertEqual(policy.deny, ())

    def test_patterns_sorted_deduplicated_normalized(self) -> None:
        policy = PathPolicy(allow=["src/*.py", "./docs/**", "src\\*.py"], deny=("b", "a"))
        self.assertEqual(policy.allow, ("docs/**", "src/*.py"))
        self.assertEqual(policy.deny, ("a", "b"))

    def test_accepts_any_iterable(self) -> None:
        policy = PathPolicy(allow=(p for p in ["b", "a"]))
        self.assertEqual(policy.allow, ("a", "b"))

    def test_is_frozen(self) -> None:
        policy = PathPolicy(allow=["a"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.allow = ("b",)  # type: ignore[misc]

    def test_equal_policies_compare_equal(self) -> None:
        self.assertEqual(PathPolicy(allow=["b", "a"]), PathPolicy(allow=("a", "b", "a")))

    def test_rejects_bare_string(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            PathPolicy(allow="src/*.py")  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a sequence"):
            PathPolicy(deny=b"x")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            PathPolicy(allow=None)  # type: ignore[arg-type]

    def test_malformed_entry_reports_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"^allow\[1\]: pattern must be a string"):
            PathPolicy(allow=["ok", 7])  # type: ignore[list-item]
        with self.assertRaisesRegex(PathAllowlistError, r"^deny\[0\]: .*traversal"):
            PathPolicy(deny=["a/../b"])
        with self.assertRaisesRegex(PathAllowlistError, r"^allow\[0\]: .*must be relative"):
            PathPolicy(allow=["/src/**"])
        with self.assertRaisesRegex(PathAllowlistError, r"^deny\[0\]: .*non-empty"):
            PathPolicy(deny=[""])


class EvaluateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(
            allow=["src/**/*.py", "docs/**", "README.md"],
            deny=["**/secrets/**", "src/**/_*.py"],
        )

    def test_allowed(self) -> None:
        self.assertEqual(
            evaluate(self.policy, "src/pkg/a.py"),
            PathDecision("src/pkg/a.py", True, ALLOWED, "src/**/*.py"),
        )

    def test_denied_wins_over_allow(self) -> None:
        self.assertEqual(
            evaluate(self.policy, "docs/secrets/key.md"),
            PathDecision("docs/secrets/key.md", False, DENIED, "**/secrets/**"),
        )
        self.assertFalse(is_allowed(self.policy, "src/pkg/_private.py"))

    def test_not_allowed(self) -> None:
        self.assertEqual(
            evaluate(self.policy, "setup.cfg"),
            PathDecision("setup.cfg", False, NOT_ALLOWED, None),
        )

    def test_reported_pattern_is_first_in_sorted_order(self) -> None:
        policy = PathPolicy(allow=["src/*", "**", "src/a.py"])
        self.assertEqual(evaluate(policy, "src/a.py").pattern, "**")

    def test_path_is_normalized_in_decision(self) -> None:
        decision = evaluate(self.policy, ".\\src\\a.py")
        self.assertEqual(decision.path, "src/a.py")
        self.assertTrue(decision.allowed)

    def test_empty_policy_allows_nothing(self) -> None:
        self.assertEqual(evaluate(PathPolicy(), "a").reason, NOT_ALLOWED)

    def test_deny_only_policy_allows_nothing(self) -> None:
        policy = PathPolicy(deny=["x"])
        self.assertEqual(evaluate(policy, "y").reason, NOT_ALLOWED)
        self.assertEqual(evaluate(policy, "x").reason, DENIED)

    def test_is_allowed(self) -> None:
        self.assertTrue(is_allowed(self.policy, "README.md"))
        self.assertFalse(is_allowed(self.policy, "src/a.txt"))

    def test_rejects_traversal_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traversal"):
            evaluate(self.policy, "src/../../etc/passwd.py")

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy, got dict"):
            evaluate({"allow": ["**"]}, "a")  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy"):
            is_allowed(None, "a")  # type: ignore[arg-type]


class BatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=["**/*.py"], deny=["build/**"])

    def test_evaluate_all_sorted_and_deduplicated(self) -> None:
        decisions = evaluate_all(self.policy, ["z.py", "build/x.py", "./z.py", "a.txt", "m\\n.py"])
        self.assertEqual(
            decisions,
            (
                PathDecision("a.txt", False, NOT_ALLOWED, None),
                PathDecision("build/x.py", False, DENIED, "build/**"),
                PathDecision("m/n.py", True, ALLOWED, "**/*.py"),
                PathDecision("z.py", True, ALLOWED, "**/*.py"),
            ),
        )

    def test_order_independent(self) -> None:
        paths = ["c.py", "a.py", "b/b.py", "build/q.py"]
        self.assertEqual(
            evaluate_all(self.policy, paths), evaluate_all(self.policy, list(reversed(paths)))
        )

    def test_filter_paths(self) -> None:
        self.assertEqual(
            filter_paths(self.policy, ["z.py", "build/x.py", "a.py", "a.py", "notes.md"]),
            ("a.py", "z.py"),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_all(self.policy, []), ())
        self.assertEqual(filter_paths(self.policy, ()), ())
        self.assertEqual(filter_paths(PathPolicy(), ["a.py"]), ())

    def test_accepts_generator(self) -> None:
        self.assertEqual(filter_paths(self.policy, (p for p in ["b.py", "a.py"])), ("a.py", "b.py"))

    def test_rejects_bare_string_or_non_iterable(self) -> None:
        for value in ("a.py", b"a.py", None, 5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "paths must be a sequence"):
                    evaluate_all(self.policy, value)  # type: ignore[arg-type]

    def test_malformed_entry_reports_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"^paths\[2\]: path '/abs' must be relative"):
            filter_paths(self.policy, ["a.py", "b.py", "/abs"])
        with self.assertRaisesRegex(PathAllowlistError, r"^paths\[0\]: path must be a string, got int"):
            evaluate_all(self.policy, [1])  # type: ignore[list-item]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy"):
            filter_paths(["**"], ["a.py"])  # type: ignore[arg-type]

    def test_inputs_not_mutated(self) -> None:
        paths = ["b.py", "a.py"]
        filter_paths(self.policy, paths)
        self.assertEqual(paths, ["b.py", "a.py"])


if __name__ == "__main__":
    unittest.main()
