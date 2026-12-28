import unittest

from repo_ready.d28a_path_allowlist_064 import (
    REASON_ALLOWED,
    REASON_DENIED,
    REASON_NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate_paths,
    filter_paths,
    match_pattern,
    normalize_path,
    normalize_pattern,
)


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_to_posix(self) -> None:
        cases = {
            "src/app.py": "src/app.py",
            "./src/app.py": "src/app.py",
            "src//pkg/./mod.py": "src/pkg/mod.py",
            "src\\pkg\\mod.py": "src/pkg/mod.py",
            "docs/": "docs",
            "a": "a",
            "...hidden": "...hidden",
            "dir/..name": "dir/..name",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_path(raw), expected)

    def test_rejects_invalid_paths(self) -> None:
        cases = {
            "": "empty",
            ".": "empty",
            "./": "empty",
            "/etc/passwd": "absolute",
            "\\\\server\\share": "absolute",
            "C:/Windows": "drive letter",
            "c:file.txt": "drive letter",
            "../secret": "traverse",
            "src/../../x": "traverse",
            "src\\..\\x": "traverse",
            "a\x00b": "NUL",
        }
        for raw, message in cases.items():
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(PathAllowlistError, message):
                    normalize_path(raw)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"src/a.py", ["a"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                    normalize_path(value)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathAllowlistError, ValueError))

    def test_pattern_normalization(self) -> None:
        self.assertEqual(normalize_pattern("./src\\**\\*.py"), "src/**/*.py")
        with self.assertRaisesRegex(PathAllowlistError, "pattern"):
            normalize_pattern("../*.py")


class TestMatchPattern(unittest.TestCase):
    def test_segment_globs(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/app.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/app.py"))
        self.assertTrue(match_pattern("src/?.py", "src/a.py"))
        self.assertFalse(match_pattern("src/?.py", "src/ab.py"))
        self.assertTrue(match_pattern("src/[ab].py", "src/b.py"))
        self.assertFalse(match_pattern("src/[!ab].py", "src/a.py"))

    def test_recursive_segment(self) -> None:
        self.assertTrue(match_pattern("src/**/*.py", "src/app.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/a/b/c.py"))
        self.assertFalse(match_pattern("src/**/*.py", "lib/a.py"))
        self.assertTrue(match_pattern("**", "any/depth/file"))
        self.assertTrue(match_pattern("**/README.md", "README.md"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))

    def test_exact_and_case_sensitive(self) -> None:
        self.assertTrue(match_pattern("README.md", "./README.md"))
        self.assertFalse(match_pattern("README.md", "readme.md"))
        self.assertFalse(match_pattern("src", "src/app.py"))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "pattern"):
            match_pattern("", "a.py")
        with self.assertRaisesRegex(PathAllowlistError, "path"):
            match_pattern("*.py", "../a.py")


class TestPathPolicy(unittest.TestCase):
    def test_patterns_sorted_and_deduplicated(self) -> None:
        policy = PathPolicy(allow=["tests/*.py", "./src/**", "src\\**"], deny=("b", "a"))
        self.assertEqual(policy.allow, ("src/**", "tests/*.py"))
        self.assertEqual(policy.deny, ("a", "b"))

    def test_defaults_are_empty_and_allow_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual((policy.allow, policy.deny), ((), ()))
        self.assertEqual(
            policy.evaluate("src/a.py"),
            PathDecision("src/a.py", False, REASON_NOT_ALLOWED, None),
        )

    def test_allow_and_deny_decisions(self) -> None:
        policy = PathPolicy(allow=["src/**", "tests/*.py"], deny=["**/*.secret", "src/vendor/**"])
        self.assertEqual(
            policy.evaluate("src/app.py"),
            PathDecision("src/app.py", True, REASON_ALLOWED, "src/**"),
        )
        self.assertEqual(
            policy.evaluate("src/vendor/lib.py"),
            PathDecision("src/vendor/lib.py", False, REASON_DENIED, "src/vendor/**"),
        )
        self.assertEqual(
            policy.evaluate("tests/key.secret"),
            PathDecision("tests/key.secret", False, REASON_DENIED, "**/*.secret"),
        )
        self.assertEqual(
            policy.evaluate("docs/index.md"),
            PathDecision("docs/index.md", False, REASON_NOT_ALLOWED, None),
        )
        self.assertTrue(policy.is_allowed("./tests/test_a.py"))
        self.assertFalse(policy.is_allowed("tests/sub/test_a.py"))

    def test_first_sorted_pattern_reported(self) -> None:
        policy = PathPolicy(allow=["src/*.py", "**"])
        self.assertEqual(policy.evaluate("src/a.py").pattern, "**")

    def test_rejects_malformed_patterns(self) -> None:
        cases = [
            ({"allow": "src/**"}, "allow must be a sequence"),
            ({"deny": 5}, "deny must be a sequence"),
            ({"allow": ["ok", ""]}, r"allow\[1\]: pattern '' is empty"),
            ({"deny": ["/abs"]}, r"deny\[0\]: .*absolute"),
            ({"allow": ["../x"]}, r"allow\[0\]: .*traverse"),
            ({"allow": [None]}, r"allow\[0\]: pattern must be a string, got NoneType"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(PathAllowlistError, message):
                    PathPolicy(**kwargs)

    def test_evaluate_rejects_bad_path(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "traverse"):
            PathPolicy(allow=["**"]).evaluate("a/../../b")


class TestEvaluateAndFilter(unittest.TestCase):
    POLICY = PathPolicy(allow=["src/**", "README.md"], deny=["src/**/*.pem"])

    def test_evaluate_sorted_and_deduplicated(self) -> None:
        decisions = evaluate_paths(
            self.POLICY,
            ["src/z.py", "README.md", "./src/z.py", "src/keys/a.pem", "docs/x.md"],
        )
        self.assertEqual(
            decisions,
            (
                PathDecision("README.md", True, REASON_ALLOWED, "README.md"),
                PathDecision("docs/x.md", False, REASON_NOT_ALLOWED, None),
                PathDecision("src/keys/a.pem", False, REASON_DENIED, "src/**/*.pem"),
                PathDecision("src/z.py", True, REASON_ALLOWED, "src/**"),
            ),
        )

    def test_filter_paths(self) -> None:
        paths = ["src\\b.py", "src/a.py", "src/k.pem", "notes.txt", "src/a.py"]
        self.assertEqual(filter_paths(self.POLICY, paths), ("src/a.py", "src/b.py"))

    def test_output_independent_of_input_order(self) -> None:
        paths = ["src/c.py", "README.md", "src/a.py", "x/y"]
        self.assertEqual(
            filter_paths(self.POLICY, paths),
            filter_paths(self.POLICY, list(reversed(paths))),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate_paths(self.POLICY, []), ())
        self.assertEqual(filter_paths(self.POLICY, iter(())), ())
        self.assertEqual(filter_paths(PathPolicy(), ["src/a.py"]), ())

    def test_accepts_generators(self) -> None:
        self.assertEqual(filter_paths(self.POLICY, (p for p in ["src/a.py"])), ("src/a.py",))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["src/a.py", 7], r"paths\[1\]: path must be a string, got int"),
            ([""], r"paths\[0\]: path '' is empty"),
            (["src/a.py", "/etc/passwd"], r"paths\[1\]: .*absolute"),
            (["../up"], r"paths\[0\]: .*traverse"),
        ]
        for paths, message in cases:
            with self.subTest(paths=paths):
                with self.assertRaisesRegex(PathAllowlistError, message):
                    evaluate_paths(self.POLICY, paths)

    def test_rejects_bad_containers(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "paths must be a sequence"):
            filter_paths(self.POLICY, "src/a.py")
        with self.assertRaisesRegex(PathAllowlistError, "paths must be a sequence"):
            filter_paths(self.POLICY, None)
        with self.assertRaisesRegex(PathAllowlistError, "policy must be a PathPolicy"):
            filter_paths({"allow": ["**"]}, ["a"])


if __name__ == "__main__":
    unittest.main()
