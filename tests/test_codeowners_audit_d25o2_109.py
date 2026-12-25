import unittest

from repo_ready.codeowners_audit_d25o2_109 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    match_path,
    parse_codeowners,
    resolve_file_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# head\n\n*.py @py # tail\n/docs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
            ),
        )


class TestMatching(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(match_path("/build/", "build/a.txt"))
        self.assertFalse(match_path("/build/", "src/build/a.txt"))
        self.assertTrue(match_path("build/", "src/build/a.txt"))
        self.assertTrue(match_path("*.js", "a/b/c.js"))
        self.assertFalse(match_path("src/*.js", "lib/src/a.js"))

    def test_directory_prefix_excludes_file_of_same_name(self) -> None:
        self.assertFalse(match_path("docs/", "docs"))

    def test_globs(self) -> None:
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_path("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_path("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_path("file?.txt", "file1.txt"))
        self.assertFalse(match_path("a?b", "a/b"))

    def test_bad_paths(self) -> None:
        for path in ("", ".", "/etc/passwd", "../x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                match_path("*", path)


class TestResolve(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        result = resolve_file_owners(rules, ["src/a.py", "b.py", "c.md", "./b.py"])
        self.assertEqual(
            list(result.items()),
            [("b.py", ("@py",)), ("c.md", ("@all",)), ("src/a.py", ("@src",))],
        )

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_file_owners((), "a.py")


class TestAudit(unittest.TestCase):
    def test_unowned_counts_and_percentage(self) -> None:
        report = audit_coverage(
            "*.py @py @org/core\n/docs/ @docs\n/docs/private/\n",
            ["z.txt", "a.py", "docs/x.md", "docs/private/y.md", "b.py", "a.py"],
        )
        self.assertEqual(report.unowned, ("docs/private/y.md", "z.txt"))
        self.assertEqual(
            report.owner_counts, (("@docs", 1), ("@org/core", 2), ("@py", 2))
        )
        self.assertEqual(report.coverage_percent, 60.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("a @u\nb @u\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_duplicate_owner_counts_once(self) -> None:
        report = audit_coverage("* @u @u\n", ["a"])
        self.assertEqual(report.owner_counts, (("@u", 1),))

    def test_dead_rules(self) -> None:
        report = audit_coverage(
            "/src/a.py @a\n/src/b.py @b\n/src/ @src\nnothing/ @n\n",
            ["src/a.py", "src/b.py"],
        )
        self.assertEqual(
            report.dead_rules,
            (DeadRule(1, "/src/a.py", (3,)), DeadRule(2, "/src/b.py", (3,))),
        )

    def test_partially_overridden_rule_is_alive(self) -> None:
        report = audit_coverage("*.py @a\n/src/ @b\n", ["x.py", "src/y.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners_skip_the_line(self) -> None:
        report = audit_coverage("* @ok\n*.py nobody @fine @-bad\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.py", "nobody"), InvalidOwner(2, "*.py", "@-bad")),
        )
        self.assertEqual(report.file_owners, (("a.py", ("@ok",)),))
        self.assertEqual(report.dead_rules, ())

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        report = audit_coverage("", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_input_order_does_not_matter(self) -> None:
        content = "* @b @a\n"
        self.assertEqual(
            audit_coverage(content, ["y", "x"]), audit_coverage(content, ["x", "y"])
        )


if __name__ == "__main__":
    unittest.main()
