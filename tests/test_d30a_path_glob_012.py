import unittest

from repo_ready.d30a_path_glob_012 import (
    MAX_PATH_LENGTH,
    MAX_PATTERN_LENGTH,
    GlobPattern,
    GlobRule,
    PathGlobError,
    compile_pattern,
    match_path,
    parse_rule,
    parse_rules,
    select_paths,
    sort_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(match_path(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(match_path(pattern, path))

    def test_literal(self) -> None:
        self.assert_matches("src/app.py", ["src/app.py"], ["src/app.pyc", "src", "app.py", "x/src/app.py"])

    def test_star_and_question_stay_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b_c.py"], ["src/a/b.py", "a.py"])
        self.assert_matches("?.txt", ["a.txt"], ["ab.txt", ".txt", "a/b.txt"])
        self.assert_matches("*", ["a", "a.py"], ["a/b"])

    def test_globstar(self) -> None:
        self.assert_matches("**/*.py", ["a.py", "x/a.py", "x/y/z/a.py"], ["a.txt", "x/a.txt"])
        self.assert_matches("src/**/test_*.py", ["src/test_a.py", "src/k/l/test_b.py"], ["test_a.py", "src/k/a.py"])
        self.assert_matches("a/**", ["a", "a/b", "a/b/c"], ["b", "ab"])
        self.assert_matches("**", ["a", "a/b/c"], [".git", "a/.git/x"])

    def test_repeated_globstar_is_collapsed(self) -> None:
        self.assertEqual(len(compile_pattern("**/**/a").segments), 2)
        self.assertTrue(match_path("**/**/a", "a"))
        self.assertTrue(match_path("**/**/a", "x/y/a"))

    def test_hidden_segments_need_literal_dot(self) -> None:
        self.assert_matches(".*", [".env", ".git"], ["env"])
        self.assert_matches("*", [], [".env"])
        self.assert_matches("[.]env", [], [".env"])
        self.assert_matches("**/.github/*.yml", [".github/ci.yml", "a/.github/ci.yml"], [".x/.github/ci.yml"])
        self.assert_matches(r"\.env", [".env"], ["xenv"])

    def test_bracket_sets(self) -> None:
        self.assert_matches("[abc].py", ["a.py", "c.py"], ["d.py", "ab.py"])
        self.assert_matches("[a-c]x", ["bx"], ["dx", "-x"])
        self.assert_matches("[!a-c]x", ["dx", "-x"], ["ax"])
        self.assert_matches("[^a]x", ["bx"], ["ax"])
        self.assert_matches("[]a]x", ["]x", "ax"], ["bx"])
        self.assert_matches("[a-]x", ["ax", "-x"], ["bx"])
        self.assert_matches(r"[\]]x", ["]x"], ["ax"])
        self.assert_matches("[*?]", ["*", "?"], ["a"])

    def test_escapes(self) -> None:
        self.assert_matches(r"\*.py", ["*.py"], ["a.py"])
        self.assert_matches(r"a\?", ["a?"], ["ab"])
        self.assert_matches(r"\[x]", ["[x]"], ["x"])
        self.assert_matches(r"\**", ["*", "*a"], ["a"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a.(b)+$", ["a.(b)+$"], ["ax(b)+$", "a.bb"])

    def test_accepts_compiled_pattern(self) -> None:
        compiled = compile_pattern("*.md")
        self.assertIsInstance(compiled, GlobPattern)
        self.assertEqual(compiled.source, "*.md")
        self.assertTrue(match_path(compiled, "README.md"))
        self.assertTrue(compiled.matches("README.md"))

    def test_long_paths_do_not_recurse(self) -> None:
        path = "/".join(["a"] * (MAX_PATH_LENGTH // 2))
        self.assertTrue(match_path("**/a", path))
        self.assertFalse(match_path("**/b", path))


class TestPatternValidation(unittest.TestCase):
    def test_rejects_malformed_patterns(self) -> None:
        bad = [
            None,
            3,
            b"*.py",
            "",
            "/abs/*.py",
            "a//b",
            "a/",
            "../x",
            "a/../b",
            "./a",
            "a/.",
            r"\.\.",
            "a**",
            "**b/c",
            "a/***",
            "[abc",
            "[!]",
            "[]",
            "[z-a]",
            "[[:alpha:]]",
            "[[.a.]]",
            "[[=a=]]",
            "a\\",
            "[a\\",
            "[a-\\",
            "a\nb",
            "a\x00b",
            "*.py\n",
            "a\x7f",
            "a" * (MAX_PATTERN_LENGTH + 1),
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(PathGlobError):
                compile_pattern(pattern)

    def test_length_boundary(self) -> None:
        self.assertEqual(compile_pattern("a" * MAX_PATTERN_LENGTH).source, "a" * MAX_PATTERN_LENGTH)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PathGlobError, ValueError))


class TestValidatePath(unittest.TestCase):
    def test_accepts_clean_paths(self) -> None:
        for path in ("a", "a/b.py", ".env", "a/..b", "x/...", "a b/c"):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_length_boundary(self) -> None:
        self.assertEqual(validate_path("a" * MAX_PATH_LENGTH), "a" * MAX_PATH_LENGTH)
        with self.assertRaises(PathGlobError):
            validate_path("a" * (MAX_PATH_LENGTH + 1))

    def test_rejects_traversal_and_malformed_paths(self) -> None:
        bad = [
            None,
            1,
            b"a",
            "",
            "/etc/passwd",
            "..",
            "../a",
            "a/../../b",
            "a/..",
            ".",
            "./a",
            "a/./b",
            "a//b",
            "a/",
            "..\\a",
            "a\\b",
            "a\n",
            "a\tb",
            "a\x85",
            "a\N{LINE SEPARATOR}b",
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(PathGlobError):
                validate_path(path)

    def test_match_path_validates_path(self) -> None:
        with self.assertRaises(PathGlobError):
            match_path("**", "../secret")


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        rule = parse_rule("!build/**")
        self.assertIsInstance(rule, GlobRule)
        self.assertTrue(rule.negated)
        self.assertEqual(rule.pattern.source, "build/**")
        self.assertEqual(rule.source, "!build/**")
        self.assertFalse(parse_rule("*.py").negated)
        self.assertIs(parse_rule(rule), rule)

    def test_escaped_bang_is_literal(self) -> None:
        rule = parse_rule(r"\!important")
        self.assertFalse(rule.negated)
        self.assertTrue(rule.pattern.matches("!important"))

    def test_rejects_malformed_rules(self) -> None:
        for rule in ("!", "!!a", "", "!/abs", "!../a", None, 5):
            with self.subTest(rule=rule), self.assertRaises(PathGlobError):
                parse_rule(rule)

    def test_parse_rules_keeps_order(self) -> None:
        rules = parse_rules(["*.py", "!test_*.py"])
        self.assertEqual([rule.source for rule in rules], ["*.py", "!test_*.py"])
        self.assertEqual(parse_rules([]), ())

    def test_parse_rules_rejects_non_iterables(self) -> None:
        for rules in ("*.py", b"*.py", None, 3):
            with self.subTest(rules=rules), self.assertRaises(PathGlobError):
                parse_rules(rules)
        with self.assertRaises(PathGlobError):
            parse_rules(["*.py", "a//b"])


class TestSortPaths(unittest.TestCase):
    def test_sorts_by_segment_and_deduplicates(self) -> None:
        paths = ["b", "a-b", "a/b", "a", "a/b", "A"]
        self.assertEqual(sort_paths(paths), ("A", "a", "a/b", "a-b", "b"))
        self.assertEqual(sort_paths(reversed(paths)), sort_paths(paths))

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), ())

    def test_rejects_bad_input(self) -> None:
        for paths in ("a", None, ["a", "../b"], ["a", 3]):
            with self.subTest(paths=paths), self.assertRaises(PathGlobError):
                sort_paths(paths)


class TestSelectPaths(unittest.TestCase):
    PATHS = [
        "src/pkg/core.py",
        "src/pkg/test_core.py",
        "README.md",
        "build/out.py",
        "build/keep/me.py",
        ".hidden/x.py",
        "src/pkg/core.py",
    ]

    def test_last_matching_rule_wins(self) -> None:
        rules = ["**/*.py", "!build/**", "build/keep/*.py", "!**/test_*.py"]
        self.assertEqual(
            select_paths(rules, self.PATHS),
            ("build/keep/me.py", "src/pkg/core.py"),
        )

    def test_negation_before_positive_is_overridden(self) -> None:
        self.assertEqual(select_paths(["!*.md", "*.md"], self.PATHS), ("README.md",))
        self.assertEqual(select_paths(["*.md", "!*.md"], self.PATHS), ())

    def test_only_negations_select_nothing(self) -> None:
        self.assertEqual(select_paths(["!**"], self.PATHS), ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(select_paths([], self.PATHS), ())
        self.assertEqual(select_paths(["**"], []), ())

    def test_accepts_parsed_rules_and_is_deterministic(self) -> None:
        rules = parse_rules(["**", "!**/*.md"])
        first = select_paths(rules, self.PATHS)
        self.assertEqual(first, select_paths(rules, list(reversed(self.PATHS))))
        self.assertEqual(first, ("build/keep/me.py", "build/out.py", "src/pkg/core.py", "src/pkg/test_core.py"))

    def test_rejects_malformed_inputs(self) -> None:
        cases = [
            ("**", self.PATHS),
            (["**"], "a"),
            (["**", "[bad"], self.PATHS),
            (["**"], ["ok", "/abs"]),
            (["**"], ["ok", None]),
            (None, self.PATHS),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(PathGlobError):
                select_paths(rules, paths)


if __name__ == "__main__":
    unittest.main()
