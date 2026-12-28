import unittest

from repo_ready.d28a_path_allowlist_144 import (
    REASON_ALLOWED,
    REASON_DENIED,
    REASON_NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate_paths,
    filter_paths,
    normalize_path,
)


class TestNormalizePath(unittest.TestCase):
    def test_already_normalized_path_is_unchanged(self) -> None:
        self.assertEqual(normalize_path("src/app/main.py"), "src/app/main.py")

    def test_converts_backslashes_and_drops_dot_and_empty_segments(self) -> None:
        self.assertEqual(normalize_path("src\\app\\main.py"), "src/app/main.py")
        self.assertEqual(normalize_path("./src//app/./main.py/"), "src/app/main.py")

    def test_single_segment_boundary(self) -> None:
        self.assertEqual(normalize_path("a"), "a")

    def test_dots_inside_names_are_not_traversal(self) -> None:
        self.assertEqual(normalize_path("..hidden/a..b/.env"), "..hidden/a..b/.env")

    def test_rejects_traversal(self) -> None:
        for path in ("../secret", "src/../../etc", "src/..", "a\\..\\b"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, r"'\.\.' segments"):
                    normalize_path(path)

    def test_rejects_absolute_paths(self) -> None:
        for path in ("/etc/passwd", "\\server\\share", "C:/repo/a.py", "c:a.py"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, "must be relative"):
                    normalize_path(path)

    def test_rejects_empty_and_whitespace(self) -> None:
        for path in ("", "   "):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, "must not be empty"):
                    normalize_path(path)

    def test_rejects_paths_naming_the_root(self) -> None:
        for path in (".", "./", ".//."):
            with self.subTest(path=path):
                with self.assertRaisesRegex(PathAllowlistError, "must name a file"):
                    normalize_path(path)

    def test_rejects_nul_bytes(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "NUL"):
            normalize_path("src/a\x00.py")

    def test_rejects_non_strings(self) -> None:
        for value in (None, 3, b"src/a.py", ["src/a.py"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                    normalize_path(value)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../x")


class TestPathPolicy(unittest.TestCase):
    def test_patterns_are_normalized_and_kept_in_order(self) -> None:
        policy = PathPolicy(allow=["./src\\**", "docs//*.md"], deny=("**/.env",))
        self.assertEqual(policy.allow, ("src/**", "docs/*.md"))
        self.assertEqual(policy.deny, ("**/.env",))

    def test_empty_allowlist_allows_nothing(self) -> None:
        policy = PathPolicy(allow=())
        self.assertEqual(
            policy.decide("src/a.py"),
            PathDecision("src/a.py", False, REASON_NOT_ALLOWED, None),
        )

    def test_allowed_path_reports_first_matching_pattern(self) -> None:
        policy = PathPolicy(allow=("src/*.py", "src/**"))
        self.assertEqual(
            policy.decide("src/a.py"),
            PathDecision("src/a.py", True, REASON_ALLOWED, "src/*.py"),
        )
        self.assertEqual(policy.decide("src/b/c.txt").pattern, "src/**")

    def test_deny_wins_over_allow(self) -> None:
        policy = PathPolicy(allow=("**",), deny=("**/*.pem", "secrets/**"))
        self.assertEqual(
            policy.decide("config/key.pem"),
            PathDecision("config/key.pem", False, REASON_DENIED, "**/*.pem"),
        )
        self.assertEqual(policy.decide("secrets/a/b").reason, REASON_DENIED)
        self.assertTrue(policy.is_allowed("README.md"))

    def test_decide_normalizes_the_path(self) -> None:
        policy = PathPolicy(allow=("src/*.py",))
        self.assertEqual(policy.decide(".\\src\\a.py").path, "src/a.py")

    def test_decide_rejects_traversal(self) -> None:
        policy = PathPolicy(allow=("**",))
        with self.assertRaisesRegex(PathAllowlistError, r"path must not contain '\.\.'"):
            policy.decide("src/../../etc/passwd")

    def test_policy_is_frozen(self) -> None:
        policy = PathPolicy(allow=("a",))
        with self.assertRaises(AttributeError):
            policy.allow = ("b",)  # type: ignore[misc]

    def test_rejects_bare_string_pattern_lists(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "allow must be an iterable"):
            PathPolicy(allow="src/**")  # type: ignore[arg-type]
        with self.assertRaisesRegex(PathAllowlistError, "deny must be an iterable"):
            PathPolicy(allow=(), deny=None)  # type: ignore[arg-type]

    def test_rejects_malformed_patterns_with_index(self) -> None:
        cases = {
            ("ok", 7): r"allow\[1\] must be a string",
            ("ok", ""): r"allow\[1\] must not be empty",
            ("../x",): r"allow\[0\] must not contain '\.\.'",
            ("/abs/*",): r"allow\[0\] must be relative",
            ("src/a**",): r"allow\[0\] may only use '\*\*' as a whole segment",
        }
        for allow, message in cases.items():
            with self.subTest(allow=allow):
                with self.assertRaisesRegex(PathAllowlistError, message):
                    PathPolicy(allow=allow)  # type: ignore[arg-type]

    def test_rejects_malformed_deny_pattern(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"deny\[0\] must be relative"):
            PathPolicy(allow=("**",), deny=("C:/x",))


class TestGlobSemantics(unittest.TestCase):
    def assertMatches(self, pattern: str, path: str, expected: bool) -> None:
        with self.subTest(pattern=pattern, path=path):
            self.assertIs(PathPolicy(allow=(pattern,)).is_allowed(path), expected)

    def test_star_does_not_cross_segments(self) -> None:
        self.assertMatches("*.py", "a.py", True)
        self.assertMatches("*.py", "src/a.py", False)
        self.assertMatches("src/*", "src/a.py", True)
        self.assertMatches("src/*", "src/pkg/a.py", False)

    def test_question_mark_matches_one_character(self) -> None:
        self.assertMatches("file?.txt", "file1.txt", True)
        self.assertMatches("file?.txt", "file.txt", False)
        self.assertMatches("file?.txt", "file12.txt", False)

    def test_character_classes(self) -> None:
        self.assertMatches("v[0-9].md", "v3.md", True)
        self.assertMatches("v[!0-9].md", "v3.md", False)
        self.assertMatches("v[!0-9].md", "vx.md", True)

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assertMatches("**/*.py", "a.py", True)
        self.assertMatches("**/*.py", "a/b/c.py", True)
        self.assertMatches("src/**/test_*.py", "src/test_a.py", True)
        self.assertMatches("src/**/test_*.py", "src/x/y/test_a.py", True)
        self.assertMatches("src/**/test_*.py", "lib/test_a.py", False)
        self.assertMatches("src/**", "src/a/b/c", True)
        self.assertMatches("src/**", "srcx/a", False)

    def test_exact_patterns_are_anchored(self) -> None:
        self.assertMatches("src/a.py", "src/a.py", True)
        self.assertMatches("src/a.py", "x/src/a.py", False)
        self.assertMatches("src", "src/a.py", False)

    def test_matching_is_case_sensitive(self) -> None:
        self.assertMatches("*.PY", "a.py", False)


class TestBulkEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(allow=("src/**", "*.md"), deny=("**/*.key",))

    def test_evaluate_paths_sorts_dedupes_and_normalizes(self) -> None:
        decisions = evaluate_paths(
            self.policy,
            ["src/z.py", "README.md", "./src/z.py", "src\\a.key", "setup.cfg"],
        )
        self.assertEqual(
            decisions,
            (
                PathDecision("README.md", True, REASON_ALLOWED, "*.md"),
                PathDecision("setup.cfg", False, REASON_NOT_ALLOWED, None),
                PathDecision("src/a.key", False, REASON_DENIED, "**/*.key"),
                PathDecision("src/z.py", True, REASON_ALLOWED, "src/**"),
            ),
        )

    def test_output_is_independent_of_input_order(self) -> None:
        paths = ["b.md", "src/c.py", "a.md", "src/b.key"]
        self.assertEqual(
            filter_paths(self.policy, paths),
            filter_paths(self.policy, list(reversed(paths))),
        )

    def test_filter_paths_returns_only_allowed(self) -> None:
        self.assertEqual(
            filter_paths(self.policy, iter(["src/b.py", "x.txt", "a.md", "src/k.key"])),
            ("a.md", "src/b.py"),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_paths(self.policy, []), ())
        self.assertEqual(filter_paths(self.policy, ()), ())

    def test_malformed_record_reports_its_index(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, r"paths\[1\] must be a string"):
            evaluate_paths(self.policy, ["a.md", None])  # type: ignore[list-item]
        with self.assertRaisesRegex(PathAllowlistError, r"paths\[2\] must not contain"):
            filter_paths(self.policy, ["a.md", "b.md", "../c.md"])

    def test_rejects_bare_string_and_non_iterables(self) -> None:
        for paths in ("src/a.py", b"src/a.py", 5):
            with self.subTest(paths=paths):
                with self.assertRaisesRegex(PathAllowlistError, "paths must be an iterable"):
                    evaluate_paths(self.policy, paths)  # type: ignore[arg-type]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy"):
            evaluate_paths({"allow": ["**"]}, ["a"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
