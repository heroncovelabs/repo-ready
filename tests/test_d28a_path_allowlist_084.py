import unittest

from repo_ready.d28a_path_allowlist_084 import (
    ALLOWED,
    DENIED,
    NOT_ALLOWED,
    PathAllowlistError,
    PathDecision,
    PathPolicy,
    evaluate_paths,
    filter_allowed,
    match_pattern,
    normalize_path,
    normalize_pattern,
)

BAD_LOCATIONS = ["/etc/passwd", "C:/x.py", "C:\\x.py", "..", "a/../b", "..\\a", "a\x00b"]


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_to_posix(self) -> None:
        cases = {
            "src/a.py": "src/a.py",
            "src\\pkg\\a.py": "src/pkg/a.py",
            "./src//a.py": "src/a.py",
            "  src/a.py  ": "src/a.py",
            "src/./a.py": "src/a.py",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_path(raw), expected)

    def test_rejects_invalid_paths(self) -> None:
        for path in ["", "   ", ".", "./", *BAD_LOCATIONS]:
            with self.subTest(path=path), self.assertRaises(PathAllowlistError):
                normalize_path(path)

    def test_trailing_slash_is_dropped(self) -> None:
        self.assertEqual(normalize_path("src/"), "src")

    def test_rejects_non_strings(self) -> None:
        for value in (None, 3, b"a.py", ["a.py"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(PathAllowlistError, "must be a string"):
                    normalize_path(value)

    def test_error_messages_are_clear(self) -> None:
        with self.assertRaisesRegex(PathAllowlistError, "escape the repository"):
            normalize_path("a/../../b")
        with self.assertRaisesRegex(PathAllowlistError, "repository-relative"):
            normalize_path("/abs")
        with self.assertRaisesRegex(PathAllowlistError, "name a file"):
            normalize_path(".")


class TestNormalizePattern(unittest.TestCase):
    def test_normalizes_and_expands_trailing_slash(self) -> None:
        self.assertEqual(normalize_pattern("src\\*.py"), "src/*.py")
        self.assertEqual(normalize_pattern("./docs/"), "docs/**")
        self.assertEqual(normalize_pattern("docs\\"), "docs/**")
        self.assertEqual(normalize_pattern("**"), "**")

    def test_rejects_invalid_patterns(self) -> None:
        for pattern in ["", " ", ".", "a**", "src/**.py", *BAD_LOCATIONS, 1, None]:
            with self.subTest(pattern=pattern), self.assertRaises(PathAllowlistError):
                normalize_pattern(pattern)


class TestMatchPattern(unittest.TestCase):
    def test_matches(self) -> None:
        cases = [
            ("src/a.py", "src/*.py", True),
            ("src/pkg/a.py", "src/*.py", False),
            ("src/pkg/a.py", "src/**/*.py", True),
            ("src/a.py", "src/**/*.py", True),
            ("src/a.py", "src/**", True),
            ("src", "src/**", True),
            ("a/b/c/d.txt", "**", True),
            ("a/b/c/d.txt", "**/c/**", True),
            ("a/b/d.txt", "**/c/**", False),
            ("README.md", "readme.md", False),
            ("a1.py", "a?.py", True),
            ("a10.py", "a?.py", False),
            ("b.py", "[ab].py", True),
            ("c.py", "[!ab].py", True),
            ("src\\a.py", "src/a.py", True),
            ("src/a.py", "src/a.py/", True),
        ]
        for path, pattern, expected in cases:
            with self.subTest(path=path, pattern=pattern):
                self.assertIs(match_pattern(path, pattern), expected)

    def test_star_never_crosses_segments(self) -> None:
        self.assertFalse(match_pattern("a/b", "*"))
        self.assertTrue(match_pattern("a/b", "*/*"))

    def test_many_recursive_segments_stay_fast(self) -> None:
        path = "/".join(["x"] * 40) + "/y"
        self.assertFalse(match_pattern(path, "/".join(["**"] * 10) + "/z"))
        self.assertTrue(match_pattern(path, "/".join(["**"] * 10) + "/y"))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(PathAllowlistError):
            match_pattern("../a", "**")
        with self.assertRaises(PathAllowlistError):
            match_pattern("a", "/a")


class TestPathPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PathPolicy(
            allow=["src/**/*.py", "tests/", "src/**/*.py"],
            deny=["**/secrets/**", "tests/fixtures/"],
        )

    def test_patterns_are_normalized_sorted_and_deduplicated(self) -> None:
        self.assertEqual(self.policy.allow, ("src/**/*.py", "tests/**"))
        self.assertEqual(self.policy.deny, ("**/secrets/**", "tests/fixtures/**"))
        self.assertEqual(PathPolicy(allow=("b", "a")), PathPolicy(allow=["a", "b", "a"]))

    def test_decisions(self) -> None:
        self.assertEqual(
            self.policy.decide("src\\pkg\\a.py"),
            PathDecision("src/pkg/a.py", True, ALLOWED, "src/**/*.py"),
        )
        self.assertEqual(
            self.policy.decide("src/secrets/key.py"),
            PathDecision("src/secrets/key.py", False, DENIED, "**/secrets/**"),
        )
        self.assertEqual(
            self.policy.decide("tests/fixtures/data.json"),
            PathDecision("tests/fixtures/data.json", False, DENIED, "tests/fixtures/**"),
        )
        self.assertEqual(
            self.policy.decide("docs/index.md"),
            PathDecision("docs/index.md", False, NOT_ALLOWED, None),
        )

    def test_deny_wins_over_allow(self) -> None:
        policy = PathPolicy(allow=["**"], deny=["*.env"])
        self.assertFalse(policy.is_allowed(".env"))
        self.assertTrue(policy.is_allowed("app.py"))

    def test_first_matching_pattern_is_deterministic(self) -> None:
        policy = PathPolicy(allow=["src/**", "**/*.py", "src/*.py"])
        self.assertEqual(policy.decide("src/a.py").pattern, "**/*.py")

    def test_empty_policy_allows_nothing(self) -> None:
        policy = PathPolicy()
        self.assertEqual((policy.allow, policy.deny), ((), ()))
        self.assertEqual(policy.decide("a.py").reason, NOT_ALLOWED)

    def test_rejects_malformed_pattern_collections(self) -> None:
        cases = [
            {"allow": "src/**"},
            {"deny": b"x"},
            {"allow": 5},
            {"allow": [None]},
            {"deny": ["../x"]},
            {"allow": ["a**b"]},
            {"allow": [""]},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(PathAllowlistError):
                PathPolicy(**kwargs)

    def test_decide_rejects_bad_paths(self) -> None:
        for path in BAD_LOCATIONS:
            with self.subTest(path=path), self.assertRaises(PathAllowlistError):
                self.policy.decide(path)

    def test_policy_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            self.policy.allow = ()


class TestEvaluatePaths(unittest.TestCase):
    policy = PathPolicy(allow=["src/**", "README.md"], deny=["src/generated/**"])

    def test_sorted_and_deduplicated(self) -> None:
        paths = ["src/b.py", "README.md", "src\\b.py", "src/generated/x.py", "docs/a.md", "./src/a.py"]
        decisions = evaluate_paths(paths, self.policy)
        self.assertEqual(
            [(d.path, d.reason) for d in decisions],
            [
                ("README.md", ALLOWED),
                ("docs/a.md", NOT_ALLOWED),
                ("src/a.py", ALLOWED),
                ("src/b.py", ALLOWED),
                ("src/generated/x.py", DENIED),
            ],
        )

    def test_order_independent(self) -> None:
        paths = ["c.py", "src/z.py", "README.md", "src/a.py"]
        self.assertEqual(
            evaluate_paths(paths, self.policy),
            evaluate_paths(reversed(paths), self.policy),
        )

    def test_filter_allowed(self) -> None:
        paths = iter(["src/z.py", "x.py", "src/generated/g.py", "README.md"])
        self.assertEqual(filter_allowed(paths, self.policy), ("README.md", "src/z.py"))

    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_paths([], self.policy), ())
        self.assertEqual(filter_allowed((), self.policy), ())

    def test_invalid_inputs(self) -> None:
        cases = [
            ("src/a.py", self.policy),
            (None, self.policy),
            (["src/a.py", 7], self.policy),
            (["/abs.py"], self.policy),
            (["src/a.py"], {"allow": ["**"]}),
        ]
        for paths, policy in cases:
            with self.subTest(paths=paths, policy=policy), self.assertRaises(PathAllowlistError):
                evaluate_paths(paths, policy)


if __name__ == "__main__":
    unittest.main()
