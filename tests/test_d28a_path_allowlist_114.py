import unittest

from repo_ready.d28a_path_allowlist_114 import (
    REASON_ALLOWED,
    REASON_DENIED,
    REASON_NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate_paths,
    filter_paths,
    matches,
    normalize_path,
    normalize_pattern,
)


class NormalizePathTest(unittest.TestCase):
    def test_plain_path_is_unchanged(self) -> None:
        self.assertEqual(normalize_path("src/pkg/a.py"), "src/pkg/a.py")

    def test_backslashes_dots_and_empty_segments_are_collapsed(self) -> None:
        self.assertEqual(normalize_path(".\\src\\\\pkg/./a.py/"), "src/pkg/a.py")

    def test_single_segment(self) -> None:
        self.assertEqual(normalize_path("README.md"), "README.md")

    def test_rejects_traversal(self) -> None:
        for value in ("../a.py", "src/../a.py", "src\\..\\a.py", ".."):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, r"'\.\.' segments"):
                    normalize_path(value)

    def test_dotted_names_are_not_traversal(self) -> None:
        self.assertEqual(normalize_path("a/..b/c..."), "a/..b/c...")

    def test_rejects_absolute_and_drive_paths(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "relative"):
            normalize_path("/etc/passwd")
        with self.assertRaisesRegex(PathAllowlistError, "relative"):
            normalize_path("\\\\server\\share")
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_path("C:\\repo\\a.py")
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_path("c:a.py")

    def test_rejects_empty_and_root_only(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
                    normalize_path(value)
        for value in (".", "./", "./."):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "does not name a file"):
                    normalize_path(value)

    def test_rejects_nul_and_non_strings(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_path("a\x00b")
        for value in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                    normalize_path(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


class NormalizePatternTest(unittest.TestCase):
    def test_normalizes_like_paths(self) -> None:
        self.assertEqual(normalize_pattern("./src\\**\\*.py"), "src/**/*.py")

    def test_rejects_partial_recursive_segment(self) -> None:
        for value in ("src/a**", "***", "**.py"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "whole path segment"):
                    normalize_pattern(value)

    def test_rejects_traversal_and_absolute(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"pattern '\.\./\*'"):
            normalize_pattern("../*")
        with self.assertRaisesRegex(PathAllowlistError, "relative"):
            normalize_pattern("/src/*")


class MatchesTest(unittest.TestCase):
    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(matches("src/*.py", "src/a.py"))
        self.assertFalse(matches("src/*.py", "src/pkg/a.py"))

    def test_question_mark_and_brackets(self) -> None:
        self.assertTrue(matches("v?/[ab].txt", "v1/a.txt"))
        self.assertFalse(matches("v?/[ab].txt", "v10/a.txt"))
        self.assertFalse(matches("v?/[!ab].txt", "v1/a.txt"))

    def test_recursive_matches_zero_or_more_segments(self) -> None:
        self.assertTrue(matches("src/**/*.py", "src/a.py"))
        self.assertTrue(matches("src/**/*.py", "src/x/y/z/a.py"))
        self.assertFalse(matches("src/**/*.py", "lib/a.py"))
        self.assertTrue(matches("**", "any/depth/file"))
        self.assertTrue(matches("**/test_*.py", "test_a.py"))
        self.assertTrue(matches("docs/**", "docs/a/b.md"))

    def test_literal_pattern_matches_exact_path_only(self) -> None:
        self.assertTrue(matches("src/a.py", "./src//a.py"))
        self.assertFalse(matches("src", "src/a.py"))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(matches("*.PY", "a.py"))

    def test_many_recursive_segments_stay_fast(self) -> None:
        pattern = "/".join(["**"] * 20 + ["x"])
        path = "/".join(["a"] * 40)
        self.assertFalse(matches(pattern, path))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(PathAllowlistError):
            matches("*", "../a")
        with self.assertRaises(PathAllowlistError):
            matches("", "a")


class PathPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(
            allow=("src/**/*.py", "tests/*.py", "README.md"),
            deny=("**/_vendor/**", "src/secret.py"),
        )

    def test_patterns_are_normalized_sorted_and_deduplicated(self) -> None:
        policy = PathPolicy(allow=["b/*", "./a/*", "a\\*"], deny=["z", "z"])
        self.assertEqual(policy.allow, ("a/*", "b/*"))
        self.assertEqual(policy.deny, ("z",))

    def test_allowed_path(self) -> None:
        self.assertEqual(
            self.policy.evaluate("src/pkg/mod.py"),
            PathDecision("src/pkg/mod.py", True, REASON_ALLOWED, "src/**/*.py"),
        )
        self.assertTrue(self.policy.is_allowed("README.md"))

    def test_deny_takes_precedence(self) -> None:
        self.assertEqual(
            self.policy.evaluate("src/secret.py"),
            PathDecision("src/secret.py", False, REASON_DENIED, "src/secret.py"),
        )
        decision = self.policy.evaluate("src/_vendor/lib.py")
        self.assertEqual((decision.reason, decision.pattern), (REASON_DENIED, "**/_vendor/**"))

    def test_unmatched_path_is_not_allowed(self) -> None:
        self.assertEqual(
            self.policy.evaluate("tests/sub/test_a.py"),
            PathDecision("tests/sub/test_a.py", False, REASON_NOT_ALLOWED, None),
        )

    def test_empty_policy_allows_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual((policy.allow, policy.deny), ((), ()))
        self.assertFalse(policy.is_allowed("a.py"))

    def test_decision_path_is_normalized(self) -> None:
        self.assertEqual(self.policy.evaluate(".\\README.md").path, "README.md")

    def test_evaluate_rejects_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'\.\.' segments"):
            self.policy.evaluate("src/../../etc/passwd.py")

    def test_rejects_malformed_pattern_collections(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be a sequence"):
            PathPolicy(allow="src/*")  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "deny must be a sequence"):
            PathPolicy(deny=5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "pattern must be a string"):
            PathPolicy(allow=("a", None))  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
            PathPolicy(deny=("",))

    def test_policy_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.policy.allow = ()  # type: ignore[misc]


class BatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=("**/*.py",), deny=("build/**",))

    def test_evaluate_paths_sorted_and_deduplicated(self) -> None:
        decisions = evaluate_paths(
            self.policy, ["z.py", "./a.py", "a.py", "build/x.py", "notes.txt"]
        )
        self.assertEqual(
            [(d.path, d.reason) for d in decisions],
            [
                ("a.py", REASON_ALLOWED),
                ("build/x.py", REASON_DENIED),
                ("notes.txt", REASON_NOT_ALLOWED),
                ("z.py", REASON_ALLOWED),
            ],
        )

    def test_filter_paths(self) -> None:
        paths = ["src\\b.py", "src/a.py", "build/c.py", "d.md", "src/a.py"]
        self.assertEqual(filter_paths(self.policy, paths), ("src/a.py", "src/b.py"))

    def test_output_is_independent_of_input_order(self) -> None:
        paths = ["c.py", "a.py", "b.py", "build/d.py"]
        self.assertEqual(
            filter_paths(self.policy, paths), filter_paths(self.policy, reversed(paths))
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_paths(self.policy, []), ())
        self.assertEqual(filter_paths(self.policy, iter(())), ())

    def test_invalid_batch_inputs(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "not a single string"):
            filter_paths(self.policy, "a.py")  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "paths must be a sequence"):
            filter_paths(self.policy, None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy"):
            evaluate_paths({"allow": ["*"]}, ["a.py"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "relative"):
            filter_paths(self.policy, ["a.py", "/abs.py"])


if __name__ == "__main__":
    unittest.main()
