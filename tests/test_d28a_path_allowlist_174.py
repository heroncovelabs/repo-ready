import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_174 import (
    ALLOWED,
    DENIED,
    NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate_paths,
    filter_paths,
    matches,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_dots_and_slashes(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("docs/./x"), "docs/x")
        self.assertEqual(normalize_path("a"), "a")

    def test_rejects_traversal_and_absolute_paths(self) -> None:
        for bad in ("/etc/passwd", "\\abs", "C:\\x", "c:x", "../x", "src/../x", "a/.."):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                normalize_path(bad)

    def test_rejects_empty_and_root_only(self) -> None:
        for bad in ("", "   ", ".", "./", ".//.", "./."):
            with self.subTest(bad=bad), self.assertRaises(PathAllowlistError):
                normalize_path(bad)

    def test_rejects_nul_and_non_strings(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_path("a\x00b")
        for bad in (None, 3, b"a", ["a"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                normalize_path(bad)  # type: ignore[arg-type]

    def test_error_messages_name_the_value(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'\.\./x'.*'\.\.'"):
            normalize_path("../x")
        with self.assertRaisesRegex(PathAllowlistError, "^pattern"):
            normalize_pattern("/abs/*")


class TestMatches(unittest.TestCase):
    def test_single_segment_wildcards_do_not_cross_slash(self) -> None:
        self.assertTrue(matches("*.py", "a.py"))
        self.assertFalse(matches("*.py", "pkg/a.py"))
        self.assertTrue(matches("src/?.py", "src/a.py"))
        self.assertFalse(matches("src/?.py", "src/ab.py"))
        self.assertTrue(matches("src/[ab].py", "src/b.py"))
        self.assertFalse(matches("src/[ab].py", "src/c.py"))

    def test_recursive_segment_matches_zero_or_more(self) -> None:
        self.assertTrue(matches("src/**/*.py", "src/a.py"))
        self.assertTrue(matches("src/**/*.py", "src/x/y/a.py"))
        self.assertFalse(matches("src/**/*.py", "tests/a.py"))
        self.assertTrue(matches("**", "any/depth/file"))
        self.assertTrue(matches("**/README.md", "README.md"))
        self.assertTrue(matches("a/**/b/**/c", "a/b/c"))
        self.assertFalse(matches("a/**/b", "a/c"))

    def test_literal_pattern_matches_exact_path_only(self) -> None:
        self.assertTrue(matches("src/a.py", "./src//a.py"))
        self.assertFalse(matches("src", "src/a.py"))
        self.assertFalse(matches("src/a.py", "src/a.py/extra"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(matches("*.PY", "a.py"))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(PathAllowlistError):
            matches("../*", "a")
        with self.assertRaises(PathAllowlistError):
            matches("*", "../a")


class TestPathPolicy(unittest.TestCase):
    def test_normalizes_sorts_and_dedupes_patterns(self) -> None:
        policy = PathPolicy(allow=["src\\**", "./docs/*", "src/**/"], deny=("b", "a"))
        self.assertEqual(policy.allow, ("docs/*", "src/**"))
        self.assertEqual(policy.deny, ("a", "b"))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            PathPolicy().allow = ("x",)  # type: ignore[misc]

    def test_rejects_malformed_pattern_collections(self) -> None:
        for bad in ("src/*", None, 5):
            with self.subTest(bad=bad), self.assertRaisesRegex(PathAllowlistError, "allow must be"):
                PathPolicy(allow=bad)  # type: ignore[arg-type]

    def test_rejects_malformed_pattern_with_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"^deny\[1\]: pattern"):
            PathPolicy(allow=["**"], deny=["ok", "../escape"])
        with self.assertRaisesRegex(PathAllowlistError, r"^allow\[0\]: pattern must be a string"):
            PathPolicy(allow=[None])  # type: ignore[list-item]

    def test_allow_match(self) -> None:
        policy = PathPolicy(allow=["src/**/*.py"])
        self.assertEqual(
            policy.evaluate("src\\pkg\\a.py"),
            PathDecision("src/pkg/a.py", True, ALLOWED, "src/**/*.py"),
        )

    def test_deny_wins_over_allow(self) -> None:
        policy = PathPolicy(allow=["**"], deny=["**/*.key"])
        self.assertEqual(
            policy.evaluate("secrets/prod.key"),
            PathDecision("secrets/prod.key", False, DENIED, "**/*.key"),
        )
        self.assertTrue(policy.is_allowed("secrets/readme.md"))

    def test_unmatched_path_is_not_allowed(self) -> None:
        policy = PathPolicy(allow=["docs/*"])
        self.assertEqual(policy.evaluate("src/a.py"), PathDecision("src/a.py", False, NOT_ALLOWED))

    def test_empty_policy_permits_nothing(self) -> None:
        policy = PathPolicy()
        self.assertFalse(policy.is_allowed("a"))
        self.assertEqual(policy.evaluate("a").reason, NOT_ALLOWED)

    def test_deciding_pattern_is_first_in_sorted_order(self) -> None:
        policy = PathPolicy(allow=["src/*", "**"])
        self.assertEqual(policy.evaluate("src/a").pattern, "**")

    def test_evaluate_rejects_traversal(self) -> None:
        with self.assertRaises(PathAllowlistError):
            PathPolicy(allow=["**"]).evaluate("src/../../etc/passwd")


class TestBatchFunctions(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=["src/**", "README.md"], deny=["src/**/_*.py"])

    def test_evaluate_paths_sorted_and_deduplicated(self) -> None:
        decisions = evaluate_paths(
            self.policy, ["src/b.py", "README.md", "./src/b.py", "src/_x.py", "tests/t.py"]
        )
        self.assertEqual(
            decisions,
            (
                PathDecision("README.md", True, ALLOWED, "README.md"),
                PathDecision("src/_x.py", False, DENIED, "src/**/_*.py"),
                PathDecision("src/b.py", True, ALLOWED, "src/**"),
                PathDecision("tests/t.py", False, NOT_ALLOWED),
            ),
        )

    def test_filter_paths(self) -> None:
        paths = ["src\\z.py", "src/a.py", "src/a.py", "src/pkg/_hidden.py", "docs/x.md"]
        self.assertEqual(filter_paths(self.policy, paths), ("src/a.py", "src/z.py"))

    def test_output_independent_of_input_order(self) -> None:
        paths = ["src/c", "src/a", "README.md", "src/b"]
        self.assertEqual(
            filter_paths(self.policy, paths), filter_paths(self.policy, reversed(paths))
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_paths(self.policy, []), ())
        self.assertEqual(filter_paths(self.policy, iter(())), ())

    def test_malformed_entry_reports_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"^paths\[2\]: path '\.\./x'"):
            filter_paths(self.policy, ["src/a", "src/b", "../x"])
        with self.assertRaisesRegex(PathAllowlistError, r"^paths\[0\]: path must be a string"):
            evaluate_paths(self.policy, [42])  # type: ignore[list-item]

    def test_rejects_bad_collection_and_policy(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "paths must be"):
            evaluate_paths(self.policy, "src/a.py")
        with self.assertRaisesRegex(PathAllowlistError, "paths must be"):
            evaluate_paths(self.policy, None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "policy must be"):
            evaluate_paths({"allow": ["**"]}, ["a"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
