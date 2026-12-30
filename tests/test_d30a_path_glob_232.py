import unittest

from repo_ready.d30a_path_glob_232 import (
    GlobError,
    GlobRule,
    compile_pattern,
    filter_paths,
    match_path,
    parse_rule,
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

    def test_literal_matches_whole_path_only(self) -> None:
        self.assert_matches("src/a.py", ["src/a.py"], ["src/a.pyc", "xsrc/a.py", "src/a", "src/a.py/b"])

    def test_star_stays_within_segment(self) -> None:
        self.assert_matches("src/*.py", ["src/a.py", "src/b.c.py"], ["src/a/b.py", "a.py"])
        self.assert_matches("*", ["README"], ["src/a.py"])

    def test_question_mark_matches_one_character(self) -> None:
        self.assert_matches("a?.txt", ["ab.txt", "a1.txt"], ["a.txt", "abc.txt", "a/.txt"])

    def test_bracket_sets_and_ranges(self) -> None:
        self.assert_matches("f[abc].py", ["fa.py", "fc.py"], ["fd.py", "f.py"])
        self.assert_matches("v[0-9]", ["v0", "v9"], ["va", "v10"])
        self.assert_matches("v[!0-9]", ["va"], ["v5"])
        self.assert_matches("v[^0-9]", ["va"], ["v5"])
        self.assert_matches("x[]]", ["x]"], ["x["])
        self.assert_matches("x[a-]", ["xa", "x-"], ["xb"])
        self.assert_matches("x[\\]a]", ["x]", "xa"], ["xb"])
        self.assert_matches("x[a-\\c]", ["xb"], ["xd"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assert_matches("a+b(1).py", ["a+b(1).py"], ["aab1.py"])
        self.assert_matches("x[.^]", ["x.", "x^"], ["xa"])

    def test_escapes(self) -> None:
        self.assert_matches("a\\*b", ["a*b"], ["axb"])
        self.assert_matches("\\[x]", ["[x]"], ["x"])

    def test_double_star_matches_zero_or_more_segments(self) -> None:
        self.assert_matches("**/test_*.py", ["test_a.py", "tests/test_a.py", "a/b/test_c.py"], ["tests/a.py"])
        self.assert_matches("src/**/x.py", ["src/x.py", "src/a/x.py", "src/a/b/x.py"], ["x.py", "src/a/y.py"])

    def test_trailing_double_star_requires_a_child(self) -> None:
        self.assert_matches("src/**", ["src/a", "src/a/b.py"], ["src", "srcx/a"])
        self.assert_matches("**", ["a", "a/b/c"], [])

    def test_repeated_double_star_collapses(self) -> None:
        self.assert_matches("a/**/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["b", "a/x"])
        self.assert_matches("a/**/**", ["a/x", "a/x/y"], ["a"])
        self.assertFalse(match_path("/".join(["**"] * 20) + "/zz", "/".join(["a"] * 200)))

    def test_wildcards_skip_hidden_names(self) -> None:
        self.assert_matches("*", ["visible"], [".hidden"])
        self.assert_matches("?git", ["xgit"], [".git"])
        self.assert_matches("[.a]x", ["ax"], [".x"])
        self.assert_matches("**/*.yml", ["ci/a.yml"], [".github/ci.yml", "ci/.a.yml"])
        self.assert_matches(".github/*", [".github/ci.yml"], ["github/ci.yml"])
        self.assert_matches("a.*", ["a.b", "a."], ["b.a"])

    def test_backslash_in_path_is_literal(self) -> None:
        self.assertTrue(match_path("a\\\\b", "a\\b"))
        self.assertFalse(match_path("a?b", "a/b"))

    def test_rejects_invalid_patterns(self) -> None:
        bad = [
            "",
            "/abs",
            "a//b",
            "a/",
            "../x",
            "a/../b",
            "a/..",
            "./a",
            "a/./b",
            "a**",
            "**b/c",
            "a/***",
            "a\\",
            "x[ab",
            "x[]",
            "x[!",
            "x[z-a]",
            "x[a-\\",
            "a\nb",
            "a\n",
            "a\x00b",
            "a\x7fb",
        ]
        for pattern in bad:
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_rejects_non_string_pattern(self) -> None:
        for pattern in (None, 3, b"a", ["a"]):
            with self.subTest(pattern=pattern), self.assertRaises(GlobError):
                compile_pattern(pattern)

    def test_rejects_invalid_paths(self) -> None:
        bad = ["", "/etc/passwd", "../x", "a/../b", "a/..", "..", ".", "./a", "a//b", "a/", "a\n", "a\tb", None, 7]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(GlobError):
                match_path("**", path)

    def test_validate_path_returns_valid_path(self) -> None:
        self.assertEqual(validate_path("a/b.c/..d"), "a/b.c/..d")
        self.assertEqual(validate_path(".env"), ".env")


class TestRules(unittest.TestCase):
    def test_parse_rule(self) -> None:
        self.assertEqual(parse_rule("src/*.py"), GlobRule("src/*.py", negated=False))
        self.assertEqual(parse_rule("!src/*.py"), GlobRule("src/*.py", negated=True))
        self.assertEqual(parse_rule("\\!x"), GlobRule("\\!x"))
        self.assertTrue(parse_rule("\\!x").matches("!x"))
        self.assertEqual(parse_rule("!!x"), GlobRule("!x", negated=True))

    def test_matches_ignores_negation(self) -> None:
        self.assertTrue(GlobRule("*.py", negated=True).matches("a.py"))

    def test_rejects_invalid_rules(self) -> None:
        for text in ("!", "", "!../x", "!/a", None, 1):
            with self.subTest(text=text), self.assertRaises(GlobError):
                parse_rule(text)
        with self.assertRaises(GlobError):
            GlobRule("a", negated="yes")
        with self.assertRaises(GlobError):
            GlobRule("a").matches("../a")


class TestSortPaths(unittest.TestCase):
    def test_sorts_by_segment_and_deduplicates(self) -> None:
        paths = ["b", "a-b", "a/b", "a/a", "a/b", "A"]
        self.assertEqual(sort_paths(paths), ["A", "a/a", "a/b", "a-b", "b"])

    def test_order_is_independent_of_input_order(self) -> None:
        paths = ["z/y", "z", "m/n/o", "m/n", ".a"]
        self.assertEqual(sort_paths(paths), sort_paths(reversed(paths)))
        self.assertEqual(sort_paths(paths), [".a", "m/n", "m/n/o", "z", "z/y"])

    def test_empty(self) -> None:
        self.assertEqual(sort_paths([]), [])

    def test_rejects_bad_input(self) -> None:
        for paths in ("abc", b"abc", None, 5, ["ok", "../bad"], ["ok", None]):
            with self.subTest(paths=paths), self.assertRaises(GlobError):
                sort_paths(paths)


class TestFilterPaths(unittest.TestCase):
    PATHS = [
        "tests/test_b.py",
        "src/pkg/__init__.py",
        "src/pkg/core.py",
        "src/pkg/vendor/lib.py",
        "README.md",
        ".github/workflows/ci.yml",
        "src/pkg/core.py",
    ]

    def test_selects_sorted_unique_matches(self) -> None:
        self.assertEqual(
            filter_paths(["**/*.py"], self.PATHS),
            ["src/pkg/__init__.py", "src/pkg/core.py", "src/pkg/vendor/lib.py", "tests/test_b.py"],
        )

    def test_negation_excludes(self) -> None:
        rules = ["src/**", "!src/pkg/vendor/**"]
        self.assertEqual(filter_paths(rules, self.PATHS), ["src/pkg/__init__.py", "src/pkg/core.py"])

    def test_last_matching_rule_wins(self) -> None:
        rules = ["src/**", "!src/pkg/vendor/**", "src/pkg/vendor/lib.py"]
        self.assertIn("src/pkg/vendor/lib.py", filter_paths(rules, self.PATHS))
        self.assertEqual(filter_paths(["!**", "README.md"], self.PATHS), ["README.md"])
        self.assertEqual(filter_paths(["README.md", "!**"], self.PATHS), [])

    def test_negation_only_selects_nothing(self) -> None:
        self.assertEqual(filter_paths(["!README.md"], self.PATHS), [])

    def test_accepts_rule_objects(self) -> None:
        rules = [GlobRule("*"), GlobRule("README.md", negated=True)]
        self.assertEqual(filter_paths(rules, ["README.md", "LICENSE", "a/b"]), ["LICENSE"])

    def test_hidden_paths_need_explicit_rules(self) -> None:
        self.assertNotIn(".github/workflows/ci.yml", filter_paths(["**"], self.PATHS))
        self.assertEqual(filter_paths([".github/**"], self.PATHS), [".github/workflows/ci.yml"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_paths([], self.PATHS), [])
        self.assertEqual(filter_paths(["**"], []), [])
        self.assertEqual(filter_paths((), iter([])), [])

    def test_is_deterministic(self) -> None:
        rules = ["**/*.py", "!tests/**"]
        self.assertEqual(filter_paths(rules, self.PATHS), filter_paths(rules, list(reversed(self.PATHS))))

    def test_rejects_malformed_input(self) -> None:
        cases = [
            ("**", self.PATHS),
            (None, self.PATHS),
            (["**", None], self.PATHS),
            (["**", "../x"], self.PATHS),
            (["!"], self.PATHS),
            (["**"], "README.md"),
            (["**"], ["README.md", "/etc/passwd"]),
            (["**"], ["README.md", ""]),
            (["**"], ["src/../../x"]),
        ]
        for rules, paths in cases:
            with self.subTest(rules=rules, paths=paths), self.assertRaises(GlobError):
                filter_paths(rules, paths)


if __name__ == "__main__":
    unittest.main()
