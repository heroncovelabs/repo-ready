import unittest

from repo_ready.d28a_path_allowlist_164 import (
    ALLOWED,
    DENIED,
    UNLISTED,
    MatchResult,
    PathAllowlistError,
    PathPolicy,
    evaluate_paths,
    filter_paths,
    match_pattern,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_posix_normalization(self) -> None:
        cases = {
            "src/a.py": "src/a.py",
            "./src/a.py": "src/a.py",
            "src//pkg/./a.py": "src/pkg/a.py",
            "src\\pkg\\a.py": "src/pkg/a.py",
            "src/pkg/": "src/pkg",
            "a": "a",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_path(raw), expected)

    def test_rejects_traversal_and_absolute(self) -> None:
        bad = ["../a.py", "src/../a.py", "src/..", "..\\a.py", "/etc/passwd", "\\a.py", "C:/a.py", "c:a.py"]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(PathAllowlistError):
                normalize_path(raw)

    def test_rejects_empty_and_malformed(self) -> None:
        for raw in ["", "   ", ".", "./", "//", "a\x00b", None, 3, b"a.py", ["a.py"]]:
            with self.subTest(raw=raw), self.assertRaises(PathAllowlistError):
                normalize_path(raw)

    def test_error_messages_are_clear(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"'\.\.' segments"):
            normalize_path("a/../b")
        with self.assertRaisesRegex(PathAllowlistError, "must be a string, got int"):
            normalize_path(1)
        with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
            normalize_path("/a")

    def test_dotted_names_are_not_traversal(self) -> None:
        self.assertEqual(normalize_path("a/...b/..c/.env"), "a/...b/..c/.env")


class TestNormalizePattern(unittest.TestCase):
    def test_normalizes_like_paths(self) -> None:
        self.assertEqual(normalize_pattern("./src\\**//*.py"), "src/**/*.py")

    def test_rejects_partial_recursive_segment(self) -> None:
        for raw in ["src/a**", "**b", "x/**.py"]:
            with self.subTest(raw=raw), self.assertRaisesRegex(PathAllowlistError, "whole path segment"):
                normalize_pattern(raw)

    def test_rejects_traversal(self) -> None:
        for raw in ["../**", "/src/*", "", None]:
            with self.subTest(raw=raw), self.assertRaises(PathAllowlistError):
                normalize_pattern(raw)


class TestMatchPattern(unittest.TestCase):
    def test_segment_globs(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_pattern("src/?.py", "src/a.py"))
        self.assertFalse(match_pattern("src/?.py", "src/ab.py"))
        self.assertTrue(match_pattern("src/[ab].py", "src/b.py"))
        self.assertFalse(match_pattern("src/[ab].py", "src/c.py"))

    def test_recursive_segment(self) -> None:
        self.assertTrue(match_pattern("src/**", "src/a.py"))
        self.assertTrue(match_pattern("src/**", "src/x/y/z.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/a.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/x/y/a.py"))
        self.assertTrue(match_pattern("**/*.md", "README.md"))
        self.assertTrue(match_pattern("**", "anything/at/all"))
        self.assertTrue(match_pattern("a/**/b/**/c", "a/b/c"))
        self.assertFalse(match_pattern("src/**/*.py", "lib/a.py"))
        self.assertFalse(match_pattern("src/**/*.py", "src/x/a.txt"))

    def test_literal_is_exact_and_case_sensitive(self) -> None:
        self.assertTrue(match_pattern("src", "src"))
        self.assertFalse(match_pattern("src", "src/a.py"))
        self.assertFalse(match_pattern("src/A.py", "src/a.py"))

    def test_inputs_are_normalized(self) -> None:
        self.assertTrue(match_pattern("./src/*.py", "src\\a.py"))

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("src/*", "../a.py")
        with self.assertRaises(PathAllowlistError):
            match_pattern("../*", "a.py")


class TestPathPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(
            allow=["src/**/*.py", "tests/*.py", "README.md"],
            deny=["src/**/_generated/**", "**/secrets.py"],
        )

    def test_patterns_sorted_and_deduplicated(self) -> None:
        policy = PathPolicy(allow=["b/*", "./a/*", "a/*"], deny=("z", "y\\x"))
        self.assertEqual(policy.allow, ("a/*", "b/*"))
        self.assertEqual(policy.deny, ("y/x", "z"))

    def test_allowed(self) -> None:
        self.assertEqual(
            self.policy.evaluate("./src/pkg/mod.py"),
            MatchResult("src/pkg/mod.py", True, ALLOWED, "src/**/*.py"),
        )
        self.assertTrue(self.policy.is_allowed("README.md"))
        self.assertTrue(self.policy.is_allowed("tests/test_x.py"))

    def test_deny_wins(self) -> None:
        self.assertEqual(
            self.policy.evaluate("src/pkg/secrets.py"),
            MatchResult("src/pkg/secrets.py", False, DENIED, "**/secrets.py"),
        )
        self.assertFalse(self.policy.is_allowed("src/_generated/x/y.py"))

    def test_unlisted(self) -> None:
        self.assertEqual(self.policy.evaluate("docs/a.md"), MatchResult("docs/a.md", False, UNLISTED, None))
        self.assertFalse(self.policy.is_allowed("tests/sub/test_x.py"))

    def test_first_sorted_pattern_decides(self) -> None:
        policy = PathPolicy(allow=["src/*", "**"], deny=["src/*.py", "**/*.py"])
        self.assertEqual(policy.evaluate("src/a.py").pattern, "**/*.py")
        self.assertEqual(policy.evaluate("src/a.txt").pattern, "**")

    def test_empty_policy_allows_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual((policy.allow, policy.deny), ((), ()))
        self.assertEqual(policy.evaluate("a.py").reason, UNLISTED)

    def test_deny_only_policy_allows_nothing(self) -> None:
        self.assertFalse(PathPolicy(deny=["*.tmp"]).is_allowed("a.py"))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            {"allow": "src/**"},
            {"allow": b"src"},
            {"allow": None},
            {"allow": 3},
            {"deny": [""]},
            {"deny": [None]},
            {"allow": ["../x"]},
            {"allow": ["/abs/*"]},
            {"allow": ["a**"]},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(PathAllowlistError):
                PathPolicy(**kwargs)

    def test_evaluate_rejects_invalid_paths(self) -> None:
        for path in ["../src/a.py", "/src/a.py", "", None]:
            with self.subTest(path=path), self.assertRaises(PathAllowlistError):
                self.policy.evaluate(path)

    def test_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.policy.allow = ("**",)


class TestBulkHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=["src/**"], deny=["src/vendor/**"])

    def test_filter_paths_sorted_and_deduplicated(self) -> None:
        paths = ["src/b.py", "docs/x.md", "./src/a.py", "src\\a.py", "src/vendor/v.py"]
        self.assertEqual(filter_paths(self.policy, paths), ("src/a.py", "src/b.py"))

    def test_filter_is_order_independent(self) -> None:
        paths = ["src/c.py", "src/a.py", "src/b.py"]
        self.assertEqual(filter_paths(self.policy, paths), filter_paths(self.policy, reversed(paths)))

    def test_evaluate_paths(self) -> None:
        self.assertEqual(
            evaluate_paths(self.policy, iter(["src/vendor/v.py", "README.md", "src/a.py"])),
            (
                MatchResult("README.md", False, UNLISTED, None),
                MatchResult("src/a.py", True, ALLOWED, "src/**"),
                MatchResult("src/vendor/v.py", False, DENIED, "src/vendor/**"),
            ),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths(self.policy, []), ())
        self.assertEqual(evaluate_paths(self.policy, ()), ())

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(PathAllowlistError):
            filter_paths(self.policy, "src/a.py")
        with self.assertRaises(PathAllowlistError):
            filter_paths(self.policy, None)
        with self.assertRaises(PathAllowlistError):
            filter_paths(self.policy, ["src/a.py", "../escape.py"])
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy"):
            evaluate_paths({"allow": ["**"]}, ["a.py"])


if __name__ == "__main__":
    unittest.main()
