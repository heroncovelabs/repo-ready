import unittest

from repo_ready.d30b_path_glob_232 import (
    MAX_PATH_LENGTH,
    GlobError,
    GlobRule,
    compile_rules,
    filter_paths,
    match_path,
    parse_rule,
    sort_paths,
    validate_path,
)


class TestMatchPath(unittest.TestCase):
    def test_literal_and_wildcards(self) -> None:
        cases = [
            ("a/b.py", "a/b.py", True),
            ("a/b.py", "a/c.py", False),
            ("*.py", "x.py", True),
            ("*.py", "pkg/x.py", False),
            ("*", "anything", True),
            ("?.txt", "a.txt", True),
            ("?.txt", "ab.txt", False),
            ("src/*/main.py", "src/app/main.py", True),
            ("src/*/main.py", "src/a/b/main.py", False),
            ("a*b*c", "abc", True),
            ("a*b*c", "axxbyyc", True),
            ("a*b*c", "axxbyy", False),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_bracket_expressions(self) -> None:
        cases = [
            ("[abc].py", "b.py", True),
            ("[abc].py", "d.py", False),
            ("[a-c]x", "cx", True),
            ("[a-c]x", "dx", False),
            ("[!a-c]x", "dx", True),
            ("[^a-c]x", "ax", False),
            ("[]]", "]", True),
            ("[!]]", "a", True),
            ("[a-]", "-", True),
            ("[[:digit:]][[:upper:]]", "7Q", True),
            ("[[:digit:]]", "x", False),
            ("[[:alpha:]_]*", "_init", True),
            ("[\\]]", "]", True),
            ("v[0-9].[0-9]", "v1.2", True),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_escapes_are_literal(self) -> None:
        self.assertTrue(match_path("a\\*b", "a*b"))
        self.assertFalse(match_path("a\\*b", "axb"))
        self.assertTrue(match_path("\\?", "?"))
        self.assertTrue(match_path("\\[x]", "[x]"))
        self.assertTrue(match_path("\\**", "*xyz"))

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertTrue(match_path("a+b(c).{d}$", "a+b(c).{d}$"))
        self.assertFalse(match_path("a.b", "axb"))

    def test_globstar_matches_zero_or_more_segments(self) -> None:
        cases = [
            ("**", "a", True),
            ("**", "a/b/c", True),
            ("**/*.py", "x.py", True),
            ("**/*.py", "a/b/x.py", True),
            ("src/**", "src/a", True),
            ("src/**", "src", True),
            ("src/**/test_*.py", "src/test_a.py", True),
            ("src/**/test_*.py", "src/a/b/test_a.py", True),
            ("src/**/test_*.py", "lib/test_a.py", False),
            ("a/**/b/**/c", "a/b/c", True),
            ("a/**/b/**/c", "a/x/b/y/z/c", True),
            ("a/**/b/**/c", "a/x/y/c", False),
            ("**/**/z", "z", True),
        ]
        for pattern, path, expected in cases:
            with self.subTest(pattern=pattern, path=path):
                self.assertIs(match_path(pattern, path), expected)

    def test_leading_period_must_be_explicit(self) -> None:
        self.assertFalse(match_path("*", ".env"))
        self.assertFalse(match_path("?env", ".env"))
        self.assertFalse(match_path("[.]env", ".env"))
        self.assertFalse(match_path("**/x", ".git/x"))
        self.assertFalse(match_path("a/*/x", "a/.hidden/x"))
        self.assertTrue(match_path(".*", ".env"))
        self.assertTrue(match_path("\\.env", ".env"))
        self.assertTrue(match_path("**/.git/*", "a/.git/config"))
        self.assertTrue(match_path("*.cfg", "setup.cfg"))

    def test_case_sensitive(self) -> None:
        self.assertFalse(match_path("*.PY", "x.py"))

    def test_deep_paths_at_length_boundary(self) -> None:
        path = "/".join(["a"] * (MAX_PATH_LENGTH // 2))
        self.assertEqual(len(path), MAX_PATH_LENGTH - 1)
        self.assertTrue(match_path("**/a", path))
        self.assertTrue(match_path("x" * MAX_PATH_LENGTH, "x" * MAX_PATH_LENGTH))
        self.assertFalse(match_path("**/b", path))


class TestValidation(unittest.TestCase):
    def test_rejects_malformed_paths(self) -> None:
        bad = [
            "",
            "/etc/passwd",
            "../secret",
            "a/../b",
            "a/..",
            "./a",
            "a/./b",
            ".",
            "a//b",
            "a/",
            "a\nb",
            "a\n",
            "a\x00b",
            "a\tb",
            "a\x7fb",
            "x" * (MAX_PATH_LENGTH + 1),
            None,
            3,
            b"a",
            ["a"],
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                validate_path(path)  # type: ignore[arg-type]
            with self.subTest(path=path, via="match"), self.assertRaises(GlobError):
                match_path("*", path)  # type: ignore[arg-type]

    def test_accepts_valid_paths(self) -> None:
        for path in ("a", ".env", "a/b/c.txt", "..a", "a..", "dir with space/f", "x" * MAX_PATH_LENGTH):
            with self.subTest(path=path):
                self.assertEqual(validate_path(path), path)

    def test_rejects_malformed_patterns(self) -> None:
        bad = [
            "",
            "/abs/*",
            "../*",
            "src/../*",
            "./*",
            "a//b",
            "a/",
            "a**",
            "**b",
            "a/x**/b",
            "***",
            "[abc",
            "[",
            "[]",
            "[!]",
            "a[b-",
            "[z-a]",
            "[[:nope:]]",
            "[[:alpha]",
            "abc\\",
            "[a\\",
            "*\n",
            "a\x00",
            "x" * (MAX_PATH_LENGTH + 1),
            None,
            1.5,
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                GlobRule(pattern)  # type: ignore[arg-type]

    def test_rejects_non_bool_negated(self) -> None:
        for negated in (1, "yes", None):
            with self.subTest(negated=negated), self.assertRaises(GlobError):
                GlobRule("*", negated=negated)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(GlobError, ValueError))


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("*.py"), GlobRule("*.py"))
        self.assertEqual(parse_rule("!*.py"), GlobRule("*.py", negated=True))
        self.assertEqual(parse_rule("!!a"), GlobRule("!a", negated=True))
        self.assertTrue(parse_rule("\\!a").matches("!a"))
        self.assertFalse(parse_rule("\\!a").negated)

    def test_parse_rule_rejects_bad_input(self) -> None:
        for text in ("!", "", "!/abs", "!../x", None, 7):
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)

    def test_rule_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_rule_is_frozen_and_hashable(self) -> None:
        rule = GlobRule("a/*")
        with self.assertRaises(AttributeError):
            rule.pattern = "b"  # type: ignore[misc]
        self.assertEqual(len({rule, GlobRule("a/*")}), 1)

    def test_compile_rules(self) -> None:
        existing = GlobRule("x")
        self.assertEqual(
            compile_rules(["a", "!b", existing]),
            (GlobRule("a"), GlobRule("b", negated=True), existing),
        )
        self.assertEqual(compile_rules([]), ())

    def test_compile_rules_rejects_bad_input(self) -> None:
        for rules in ("*.py", b"*.py", ["ok", 3], ["ok", ""], ["[bad"]):
            with self.subTest(rules=rules), self.assertRaises(GlobError):
                compile_rules(rules)  # type: ignore[arg-type]


class TestSortPaths(unittest.TestCase):
    def test_sorts_by_segment_and_deduplicates(self) -> None:
        paths = ["b", "a/b", "a-b", "a/b", "A", "a/a/z", "a"]
        self.assertEqual(sort_paths(paths), ["A", "a", "a/a/z", "a/b", "a-b", "b"])

    def test_order_independent(self) -> None:
        paths = ["z/y", "z", "m/n/o", "m/n", ".x"]
        self.assertEqual(sort_paths(paths), sort_paths(reversed(paths)))

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), [])

    def test_rejects_bad_input(self) -> None:
        for paths in ("a/b", b"a", ["ok", "../x"], ["ok", None], ["ok", ["nested"]]):
            with self.subTest(paths=paths), self.assertRaises(GlobError):
                sort_paths(paths)  # type: ignore[arg-type]


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "src/app/main.py",
        "src/app/test_main.py",
        "README.md",
        "tests/test_app.py",
        "src/app/data.json",
        ".github/workflows/ci.yml",
        "src/vendor/lib.py",
    ]

    def test_selects_and_sorts(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["**/*.py"]),
            ["src/app/main.py", "src/app/test_main.py", "src/vendor/lib.py", "tests/test_app.py"],
        )

    def test_negation_removes_matches(self) -> None:
        self.assertEqual(
            filter_paths(self.PATHS, ["**/*.py", "!**/test_*.py", "!src/vendor/**"]),
            ["src/app/main.py"],
        )

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/app/**", "src/app/main.py"]
        self.assertEqual(
            filter_paths(self.PATHS, rules),
            ["src/app/main.py", "src/vendor/lib.py"],
        )

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(self.PATHS, ["!*.md"]), [])

    def test_hidden_entries_need_explicit_pattern(self) -> None:
        self.assertNotIn(".github/workflows/ci.yml", filter_paths(self.PATHS, ["**"]))
        self.assertEqual(filter_paths(self.PATHS, [".github/**"]), [".github/workflows/ci.yml"])

    def test_rule_objects_accepted(self) -> None:
        rules = [GlobRule("*.md"), GlobRule("README.md", negated=True)]
        self.assertEqual(filter_paths(self.PATHS, rules), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], ["**"]), [])
        self.assertEqual(filter_paths(self.PATHS, []), [])
        self.assertEqual(filter_paths([], []), [])

    def test_deterministic_and_deduplicated(self) -> None:
        paths = self.PATHS + list(reversed(self.PATHS))
        first = filter_paths(paths, ["**/*"])
        self.assertEqual(first, filter_paths(reversed(paths), ["**/*"]))
        self.assertEqual(len(first), len(set(first)))

    def test_accepts_generators(self) -> None:
        self.assertEqual(filter_paths((p for p in ["b", "a"]), (r for r in ["*"])), ["a", "b"])

    def test_rejects_traversal_and_malformed_records(self) -> None:
        cases = [
            (["ok.py", "../etc/passwd"], ["**"]),
            (["ok.py", "/abs.py"], ["**"]),
            (["ok.py", ""], ["**"]),
            (["ok.py", 5], ["**"]),
            ("ok.py", ["**"]),
            (["ok.py"], "**"),
            (["ok.py"], ["**", "!../x"]),
            (["ok.py"], ["**", None]),
        ]
        for paths, rules in cases:
            with self.subTest(paths=paths, rules=rules), self.assertRaises(GlobError):
                filter_paths(paths, rules)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
