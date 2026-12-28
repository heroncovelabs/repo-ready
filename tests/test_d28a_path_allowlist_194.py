import dataclasses
import unittest

from repo_ready.d28a_path_allowlist_194 import (
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    Verdict,
    evaluate_paths,
    filter_allowed,
    match_path,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_posix_normalization(self) -> None:
        cases = {
            "src/a.py": "src/a.py",
            "./src//a.py": "src/a.py",
            "src\\pkg\\a.py": "src/pkg/a.py",
            "  docs/x.md  ": "docs/x.md",
            "src/./a.py/": "src/a.py",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_path(raw), expected)

    def test_dotted_names_are_not_traversal(self) -> None:
        self.assertEqual(normalize_path("..hidden/...x"), "..hidden/...x")

    def test_rejects_traversal(self) -> None:
        for raw in ("../a", "src/../../a", "src/..", "..\\a", ".."):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(PathAllowlistError, "must not escape"):
                    normalize_path(raw)

    def test_rejects_absolute_and_drive(self) -> None:
        for raw in ("/etc/passwd", "\\a", "C:/a", "c:a", "//server/share/a"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(PathAllowlistError, "repository-relative"):
                    normalize_path(raw)

    def test_rejects_empty_and_root(self) -> None:
        for raw in ("", "   "):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(PathAllowlistError, "non-empty"):
                    normalize_path(raw)
        for raw in (".", "./", "./."):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(PathAllowlistError, "repository root"):
                    normalize_path(raw)

    def test_rejects_nul_and_non_strings(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_path("a\x00b")
        for raw in (None, 3, b"a", ["a"]):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(PathAllowlistError, "must be a string, got"):
                    normalize_path(raw)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../x")

    def test_pattern_errors_are_labelled(self) -> None:
        self.assertEqual(normalize_pattern("./src\\**"), "src/**")
        with self.assertRaisesRegex(PathAllowlistError, "^pattern must not escape"):
            normalize_pattern("**/../x")


class TestMatchPath(unittest.TestCase):
    def test_literal(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/a.py"))
        self.assertFalse(match_path("src/a.py", "src"))
        self.assertFalse(match_path("src", "src/a.py"))

    def test_single_segment_wildcards(self) -> None:
        self.assertTrue(match_path("src/a.py", "src/*.py"))
        self.assertTrue(match_path("src/a.py", "src/?.py"))
        self.assertTrue(match_path("src/b.py", "src/[ab].py"))
        self.assertFalse(match_path("src/c.py", "src/[ab].py"))
        self.assertFalse(match_path("src/pkg/a.py", "src/*.py"))
        self.assertFalse(match_path("src/pkg/a.py", "src/*"))

    def test_recursive_wildcard(self) -> None:
        self.assertTrue(match_path("a.py", "**/*.py"))
        self.assertTrue(match_path("src/pkg/a.py", "**/*.py"))
        self.assertTrue(match_path("docs/a.md", "docs/**"))
        self.assertTrue(match_path("docs/x/y/z.md", "docs/**"))
        self.assertTrue(match_path("src/a/b/c/test_x.py", "src/**/test_*.py"))
        self.assertTrue(match_path("src/test_x.py", "src/**/test_*.py"))
        self.assertTrue(match_path("anything/at/all", "**"))
        self.assertTrue(match_path("a/b", "**/**/b"))
        self.assertFalse(match_path("docs", "docs/**/x"))
        self.assertFalse(match_path("lib/a.md", "docs/**"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("SRC/A.PY", "src/*.py"))

    def test_normalizes_both_sides(self) -> None:
        self.assertTrue(match_path(".\\src\\a.py", "./src//*.py"))

    def test_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "^path must not escape"):
            match_path("../a.py", "*.py")
        with self.assertRaisesRegex(PathAllowlistError, "^pattern must be repository-relative"):
            match_path("a.py", "/*.py")


class TestPathPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(
            allow=("src/**", "docs/*.md", "README.md"),
            deny=("**/secrets/**", "src/**/*.pem"),
        )

    def test_patterns_sorted_deduplicated_normalized(self) -> None:
        policy = PathPolicy(allow=["b/*", "./a/**", "a\\**", "b/*"], deny=["z", "y"])
        self.assertEqual(policy.allow, ("a/**", "b/*"))
        self.assertEqual(policy.deny, ("y", "z"))

    def test_allowed(self) -> None:
        self.assertEqual(
            self.policy.evaluate("src/pkg/a.py"),
            PathDecision("src/pkg/a.py", Verdict.ALLOWED, "src/**", None),
        )
        self.assertTrue(self.policy.is_allowed("README.md"))
        self.assertTrue(self.policy.is_allowed("docs/guide.md"))

    def test_deny_wins_over_allow(self) -> None:
        decision = self.policy.evaluate("src/secrets/key.txt")
        self.assertEqual(decision.verdict, Verdict.DENIED)
        self.assertEqual(decision.matched_allow, "src/**")
        self.assertEqual(decision.matched_deny, "**/secrets/**")
        self.assertFalse(decision.allowed)

    def test_deny_without_allow_match(self) -> None:
        decision = self.policy.evaluate("secrets/x")
        self.assertEqual(decision, PathDecision("secrets/x", Verdict.DENIED, None, "**/secrets/**"))

    def test_not_allowed(self) -> None:
        for path in ("docs/sub/guide.md", "readme.md", "setup.py"):
            with self.subTest(path=path):
                decision = self.policy.evaluate(path)
                self.assertEqual(decision.verdict, Verdict.NOT_ALLOWED)
                self.assertIsNone(decision.matched_allow)
                self.assertIsNone(decision.matched_deny)

    def test_first_match_in_sorted_order(self) -> None:
        policy = PathPolicy(allow=("src/*.py", "**", "src/**"))
        self.assertEqual(policy.evaluate("src/a.py").matched_allow, "**")

    def test_empty_policy_allows_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual(policy.allow, ())
        self.assertEqual(policy.evaluate("a").verdict, Verdict.NOT_ALLOWED)

    def test_evaluate_normalizes_path(self) -> None:
        self.assertEqual(self.policy.evaluate(".\\src\\a.py").path, "src/a.py")

    def test_evaluate_rejects_traversal(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "must not escape"):
            self.policy.is_allowed("src/../../etc/passwd")

    def test_verdict_values(self) -> None:
        self.assertEqual(
            [v.value for v in Verdict], ["allowed", "denied", "not-allowed"]
        )

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.policy.allow = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.policy.evaluate("a").path = "b"  # type: ignore[misc]

    def test_malformed_pattern_records(self) -> None:
        cases = [
            ({"allow": "src/**"}, "^allow must be a sequence of strings, not a single string$"),
            ({"deny": b"x"}, "^deny must be a sequence of strings, not a single string$"),
            ({"allow": 5}, "^allow must be a sequence of strings, got int$"),
            ({"allow": ("ok", None)}, r"^allow\[1\]: pattern must be a string, got NoneType$"),
            ({"deny": ("../x",)}, r"^deny\[0\]: pattern must not escape the repository"),
            ({"allow": ("",)}, r"^allow\[0\]: pattern must be a non-empty string$"),
            ({"allow": (".",)}, r"^allow\[0\]: pattern must not be the repository root"),
            ({"deny": ("/abs",)}, r"^deny\[0\]: pattern must be repository-relative"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(PathAllowlistError, message):
                    PathPolicy(**kwargs)  # type: ignore[arg-type]

    def test_accepts_generators(self) -> None:
        policy = PathPolicy(allow=(p for p in ["b", "a"]))
        self.assertEqual(policy.allow, ("a", "b"))


class TestEvaluatePaths(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=("src/**",), deny=("src/vendor/**",))

    def test_sorted_and_deduplicated(self) -> None:
        decisions = evaluate_paths(
            self.policy, ["src/b.py", "README.md", "./src/b.py", "src/vendor/x.py", "src\\a.py"]
        )
        self.assertEqual(
            [(d.path, d.verdict) for d in decisions],
            [
                ("README.md", Verdict.NOT_ALLOWED),
                ("src/a.py", Verdict.ALLOWED),
                ("src/b.py", Verdict.ALLOWED),
                ("src/vendor/x.py", Verdict.DENIED),
            ],
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        paths = ["z/1", "src/c", "src/a", "src/vendor/q", "a"]
        self.assertEqual(
            evaluate_paths(self.policy, paths),
            evaluate_paths(self.policy, list(reversed(paths))),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_paths(self.policy, []), ())
        self.assertEqual(filter_allowed(self.policy, iter(())), ())

    def test_filter_allowed(self) -> None:
        self.assertEqual(
            filter_allowed(self.policy, ["src/z.py", "src/vendor/a.py", "docs/a.md", "src/a.py"]),
            ("src/a.py", "src/z.py"),
        )

    def test_malformed_path_records(self) -> None:
        cases = [
            (["ok", 7], r"^paths\[1\]: path must be a string, got int$"),
            (["../up"], r"^paths\[0\]: path must not escape the repository"),
            (["a", "", "b"], r"^paths\[1\]: path must be a non-empty string$"),
            ("src/a.py", "^paths must be a sequence of strings, not a single string$"),
            (None, "^paths must be a sequence of strings, got NoneType$"),
        ]
        for paths, message in cases:
            with self.subTest(paths=paths):
                with self.assertRaisesRegex(PathAllowlistError, message):
                    evaluate_paths(self.policy, paths)  # type: ignore[arg-type]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "^policy must be a PathPolicy, got dict$"):
            evaluate_paths({"allow": ["**"]}, ["a"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
