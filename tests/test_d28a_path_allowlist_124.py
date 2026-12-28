import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_124 import (
    REASON_ALLOWED,
    REASON_DENIED,
    REASON_NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate_paths,
    filter_paths,
    glob_match,
    normalize_path,
    normalize_pattern,
)

INVALID_PATHS = (
    "",
    "   ",
    ".",
    "./",
    "/etc/passwd",
    "\\abs",
    "C:\\x",
    "c:/x",
    "../x",
    "src/../../x",
    "src/..",
    "src\\..\\x",
    "a\x00b",
)


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_dots_and_slashes(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("docs/./x"), "docs/x")
        self.assertEqual(normalize_path("a"), "a")

    def test_keeps_dotted_names_that_are_not_traversal(self) -> None:
        self.assertEqual(normalize_path(".github/x.yml"), ".github/x.yml")
        self.assertEqual(normalize_path("a/..b/c.."), "a/..b/c..")

    def test_rejects_invalid_paths(self) -> None:
        for bad in INVALID_PATHS:
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                normalize_path(bad)

    def test_rejects_non_strings(self) -> None:
        for bad in (None, 1, b"src/a.py", ["src"]):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_error_messages_name_the_problem(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'\.\.' segments"):
            normalize_path("../x")
        with self.assertRaisesRegex(PathAllowlistError, "absolute"):
            normalize_path("/x")
        with self.assertRaisesRegex(PathAllowlistError, "drive letter"):
            normalize_path("D:/x")
        with self.assertRaisesRegex(PathAllowlistError, "got int"):
            normalize_path(3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "^pattern"):
            normalize_pattern("../*")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))


class TestGlobMatch(unittest.TestCase):
    def test_literal_and_wildcards(self) -> None:
        self.assertTrue(glob_match("src/a.py", "src/a.py"))
        self.assertTrue(glob_match("src/*.py", "src/a.py"))
        self.assertTrue(glob_match("src/?.py", "src/a.py"))
        self.assertTrue(glob_match("src/[ab].py", "src/b.py"))
        self.assertFalse(glob_match("src/[ab].py", "src/c.py"))
        self.assertFalse(glob_match("src/a.py", "src/a.pyc"))

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertFalse(glob_match("src/*", "src/pkg/a.py"))
        self.assertFalse(glob_match("*.py", "src/a.py"))

    def test_recursive_segment(self) -> None:
        self.assertTrue(glob_match("src/**", "src/a.py"))
        self.assertTrue(glob_match("src/**", "src/pkg/deep/a.py"))
        self.assertTrue(glob_match("**/*.py", "a.py"))
        self.assertTrue(glob_match("**/*.py", "src/pkg/a.py"))
        self.assertTrue(glob_match("src/**/a.py", "src/a.py"))
        self.assertTrue(glob_match("src/**/a.py", "src/x/y/a.py"))
        self.assertTrue(glob_match("**", "anything/at/all"))
        self.assertFalse(glob_match("src/**/a.py", "lib/a.py"))
        self.assertFalse(glob_match("src/**", "srcx/a.py"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(glob_match("README.md", "readme.md"))

    def test_normalizes_both_sides(self) -> None:
        self.assertTrue(glob_match("./src\\*.py", "src//a.py"))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(PathAllowlistError):
            glob_match("src/*", "../a")
        with self.assertRaises(PathAllowlistError):
            glob_match("/src/*", "src/a")


class TestPathPolicy(unittest.TestCase):
    def test_patterns_are_normalized_sorted_and_deduplicated(self) -> None:
        policy = PathPolicy(allow=["src/**", "./docs/*.md", "src//**"], deny=("b", "a"))
        self.assertEqual(policy.allow, ("docs/*.md", "src/**"))
        self.assertEqual(policy.deny, ("a", "b"))

    def test_policy_is_frozen(self) -> None:
        policy = PathPolicy(allow=("src/**",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.allow = ()  # type: ignore[misc]

    def test_allowed_path(self) -> None:
        policy = PathPolicy(allow=("src/**",))
        self.assertEqual(
            policy.evaluate("./src\\a.py"),
            PathDecision("src/a.py", True, REASON_ALLOWED, "src/**"),
        )
        self.assertTrue(policy.is_allowed("src/a.py"))

    def test_deny_wins_over_allow(self) -> None:
        policy = PathPolicy(allow=("src/**",), deny=("src/**/secret*",))
        decision = policy.evaluate("src/conf/secret.txt")
        self.assertEqual(
            decision,
            PathDecision("src/conf/secret.txt", False, REASON_DENIED, "src/**/secret*"),
        )
        self.assertTrue(policy.is_allowed("src/conf/public.txt"))

    def test_deny_applies_even_without_allow_match(self) -> None:
        policy = PathPolicy(allow=("src/**",), deny=("*.lock",))
        self.assertEqual(policy.evaluate("poetry.lock").reason, REASON_DENIED)

    def test_unmatched_path_is_not_allowed(self) -> None:
        policy = PathPolicy(allow=("src/**",))
        self.assertEqual(
            policy.evaluate("tests/t.py"),
            PathDecision("tests/t.py", False, REASON_NOT_ALLOWED, None),
        )

    def test_empty_policy_allows_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual(policy.allow, ())
        self.assertEqual(policy.deny, ())
        self.assertFalse(policy.is_allowed("a.py"))

    def test_first_matching_pattern_in_sorted_order_is_reported(self) -> None:
        policy = PathPolicy(allow=("src/*.py", "**", "src/**"))
        self.assertEqual(policy.evaluate("src/a.py").pattern, "**")

    def test_rejects_malformed_pattern_collections(self) -> None:
        for field in ("allow", "deny"):
            for bad in ("src/**", b"src", 5, None):
                with self.subTest(field=field, bad=bad), self.assertRaises(PathAllowlistError):
                    PathPolicy(**{field: bad})

    def test_rejects_malformed_patterns(self) -> None:
        for bad in ("", "../x", "/abs/*", 7, "."):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                PathPolicy(allow=("ok", bad))  # type: ignore[arg-type]

    def test_evaluate_rejects_traversal(self) -> None:
        policy = PathPolicy(allow=("**",))
        for bad in INVALID_PATHS:
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                policy.evaluate(bad)


class TestBulkHelpers(unittest.TestCase):
    POLICY = PathPolicy(allow=("src/**", "README.md"), deny=("src/**/*.pyc",))

    def test_filter_paths_sorted_and_deduplicated(self) -> None:
        paths = ["src/b.py", "README.md", "./src/a.py", "src\\b.py", "tests/t.py", "src/x.pyc"]
        self.assertEqual(
            filter_paths(paths, self.POLICY),
            ("README.md", "src/a.py", "src/b.py"),
        )

    def test_filter_paths_accepts_generators(self) -> None:
        self.assertEqual(filter_paths((p for p in ["src/a.py"]), self.POLICY), ("src/a.py",))

    def test_empty_input(self) -> None:
        self.assertEqual(filter_paths([], self.POLICY), ())
        self.assertEqual(evaluate_paths((), self.POLICY), ())

    def test_evaluate_paths_reports_every_path_in_order(self) -> None:
        decisions = evaluate_paths(["tests/t.py", "src/x.pyc", "src/a.py"], self.POLICY)
        self.assertEqual(
            decisions,
            (
                PathDecision("src/a.py", True, REASON_ALLOWED, "src/**"),
                PathDecision("src/x.pyc", False, REASON_DENIED, "src/**/*.pyc"),
                PathDecision("tests/t.py", False, REASON_NOT_ALLOWED, None),
            ),
        )

    def test_output_is_independent_of_input_order(self) -> None:
        paths = ["src/c.py", "README.md", "src/a.py", "docs/x.md"]
        self.assertEqual(
            evaluate_paths(paths, self.POLICY),
            evaluate_paths(list(reversed(paths)), self.POLICY),
        )

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(PathAllowlistError):
            filter_paths("src/a.py", self.POLICY)
        with self.assertRaises(PathAllowlistError):
            filter_paths(42, self.POLICY)  # type: ignore[arg-type]
        with self.assertRaises(PathAllowlistError):
            filter_paths(["src/a.py", None], self.POLICY)  # type: ignore[list-item]
        with self.assertRaises(PathAllowlistError):
            filter_paths(["src/../../etc/passwd"], self.POLICY)
        with self.assertRaisesRegex(PathAllowlistError, "PathPolicy"):
            evaluate_paths(["src/a.py"], {"allow": ["**"]})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
