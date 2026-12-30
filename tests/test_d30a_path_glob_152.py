import unittest

from repo_ready.d30a_path_glob_152 import (
    GlobError,
    GlobRule,
    filter_paths,
    glob_match,
    parse_rule,
    parse_rules,
    validate_path,
)


class TestGlobMatch(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], non_matching: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(glob_match(pattern, path))
        for path in non_matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(glob_match(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "src/b.py", "a.py", "x/src/a.py"])

    def test_star_and_question_stay_in_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b.c.py"], ["src/x/a.py", "a.py"])
        self.assert_matches("?.txt", ["a.txt"], ["ab.txt", ".txt", "a/b.txt"])
        self.assert_matches("a*", ["a", "abc"], ["a/b", "ba"])

    def test_bracket_expressions(self) -> None:
        self.assert_matches("file[0-9].txt", ["file0.txt", "file9.txt"], ["filea.txt", "file10.txt"])
        self.assert_matches("[!a]x", ["bx", "-x"], ["ax", "x"])
        self.assert_matches("[^a]x", ["bx"], ["ax"])
        self.assert_matches("[]]", ["]"], ["a"])
        self.assert_matches("[a-]", ["a", "-"], ["b"])
        self.assert_matches(r"[\]a]", ["]", "a"], ["b"])
        self.assert_matches("[*?]", ["*", "?"], ["a"])

    def test_escapes(self) -> None:
        self.assert_matches(r"a\*b", ["a*b"], ["axb"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])
        self.assert_matches(r"what\?", ["what?"], ["whats"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(c).{d}$", ["a+b(c).{d}$"], ["aab(c).{d}$"])

    def test_recursive_wildcard(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py", "a/b/test_c.py"], ["tests/a.py"])
        self.assert_matches("src/**/x.py", ["src/x.py", "src/a/x.py", "src/a/b/x.py"], ["x.py", "src/a/y.py"])
        self.assert_matches("src/**", ["src/a", "src/a/b.py"], ["src", "lib/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])
        self.assert_matches("a/**/**/b", ["a/b", "a/x/y/b"], ["a/x"])

    def test_hidden_entries_need_literal_dot(self) -> None:
        self.assert_matches("*", ["a"], [".env"])
        self.assert_matches("?env", [], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches("**/*.py", ["a/b.py"], [".git/a.py", "a/.hidden/b.py", "a/.b.py"])
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches(r"\.env", [".env"], [])
        self.assert_matches(".github/**", [".github/workflows/ci.yml"], [])

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(glob_match("*.PY", "a.py"))


class TestPatternValidation(unittest.TestCase):
    def test_rejects_malformed_patterns(self) -> None:
        bad = [
            "",
            " a",
            "a ",
            "a\n",
            "a\tb",
            "a\x00b",
            "a\x85b",
            "a" + chr(0x2028) + "b",
            "/abs",
            "a/",
            "a//b",
            "../a",
            "a/../b",
            "./a",
            "a/.",
            r"\.\.",
            "a**",
            "**a",
            "***",
            "a/b**/c",
            "[abc",
            "[]",
            "[!]",
            "a[b/c]",
            "[z-a]",
            "[[:alpha:]]",
            "a\\",
            r"[a\\",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobRule(pattern)

    def test_rejects_non_string_pattern_and_flag(self) -> None:
        for kwargs in ({"pattern": None}, {"pattern": 3}, {"pattern": b"a"}, {"pattern": "a", "negated": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(GlobError):
                GlobRule(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestValidatePath(unittest.TestCase):
    def test_accepts_relative_paths(self) -> None:
        for path in ("a", "src/a.py", ".env", "a/..b/c", "a b/c.txt", "...x"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_unsafe_paths(self) -> None:
        bad = ["", "/etc/passwd", "../a", "a/../../b", "a/..", ".", "./a", "a/./b", "a//b", "a/",
               "a\\b", "..\\a", "a\n", " a", "a\x7f", "a\x85b", "a" + chr(0x2028) + "b", None, 1, ["a"]]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)

    def test_matching_validates_path(self) -> None:
        for path in ("../a.py", "/a.py", "a//b.py"):
            with self.subTest(path=path), self.assertRaises(GlobError):
                glob_match("**", path)


class TestParseRule(unittest.TestCase):
    def test_positive_and_negated(self) -> None:
        self.assertEqual(parse_rule("src/**"), GlobRule("src/**"))
        self.assertEqual(parse_rule("!src/gen/**"), GlobRule("src/gen/**", negated=True))

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule(r"\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.matches("!important"))

    def test_rejects_bad_rules(self) -> None:
        for text in ("", "!", "!!a", "! a", "!../a", "!/a", None, 5):
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)

    def test_parse_rules(self) -> None:
        rule = GlobRule("x")
        self.assertEqual(parse_rules(["a", "!b", rule]), (GlobRule("a"), GlobRule("b", True), rule))
        self.assertEqual(parse_rules([]), ())
        for rules in ("a", b"a", 3, ["a", None]):
            with self.subTest(rules=rules), self.assertRaises(GlobError):
                parse_rules(rules)

    def test_rule_is_hashable_with_clean_repr(self) -> None:
        self.assertEqual(len({GlobRule("a"), GlobRule("a"), GlobRule("a", True)}), 2)
        self.assertEqual(repr(GlobRule("a")), "GlobRule(pattern='a', negated=False)")


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/b.py",
        "src/gen/out.py",
        "README.md",
        "src/pkg/a.py",
        "tests/test_a.py",
        "src/pkg-extra/c.py",
        ".git/config",
    ]

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(
            filter_paths(["src/**", "!src/gen/**"], self.PATHS),
            ("src/pkg/a.py", "src/pkg/b.py", "src/pkg-extra/c.py"),
        )
        self.assertEqual(
            filter_paths(["src/**", "!src/gen/**", "src/gen/out.py"], self.PATHS),
            ("src/gen/out.py", "src/pkg/a.py", "src/pkg/b.py", "src/pkg-extra/c.py"),
        )

    def test_negation_before_positive_is_overridden(self) -> None:
        self.assertEqual(filter_paths(["!**/a.py", "**/*.py"], ["x/a.py", "b.py"]), ("b.py", "x/a.py"))

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(filter_paths(["!**"], self.PATHS), ())

    def test_sorting_is_segment_wise_and_deterministic(self) -> None:
        paths = ["a/b", "a-b", "a/a", "B", "a"]
        expected = ("B", "a", "a/a", "a/b", "a-b")
        self.assertEqual(filter_paths(["**"], paths), expected)
        self.assertEqual(filter_paths(["**"], reversed(paths)), expected)

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(filter_paths(["*.md", "README.md"], ["README.md", "README.md"]), ("README.md",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), ())
        self.assertEqual(filter_paths(["**"], []), ())
        self.assertEqual(filter_paths([], []), ())

    def test_accepts_generators_and_rule_objects(self) -> None:
        rules = (rule for rule in [GlobRule("tests/*.py"), "README.md"])
        self.assertEqual(filter_paths(rules, iter(self.PATHS)), ("README.md", "tests/test_a.py"))

    def test_hidden_paths_need_explicit_rule(self) -> None:
        self.assertNotIn(".git/config", filter_paths(["**"], self.PATHS))
        self.assertEqual(filter_paths([".git/*"], self.PATHS), (".git/config",))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (["**"], ["ok.py", "../escape.py"]),
            (["**"], ["ok.py", None]),
            ([], ["/abs"]),
            (["**"], "a.py"),
            (["**"], 3),
            ("**", ["a.py"]),
            (["**", "["], ["a.py"]),
            ([None], ["a.py"]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(GlobError):
                filter_paths(rules, paths)


if __name__ == "__main__":
    unittest.main()
