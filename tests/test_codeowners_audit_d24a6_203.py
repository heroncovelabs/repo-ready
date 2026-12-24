import unittest

from repo_ready.codeowners_audit_d24a6_203 import (
    CodeownersRule,
    InvalidOwner,
    ShadowedRule,
    audit_coverage,
    parse_codeowners,
    path_matches,
)


class TestParseAndMatch(unittest.TestCase):
    def test_parses_comments_and_line_numbers(self) -> None:
        rules = parse_codeowners("# top\n\n*.py @py  # trailing\n/docs/ @docs\n")
        self.assertEqual(
            rules,
            (CodeownersRule(3, "*.py", ("@py",)), CodeownersRule(4, "/docs/", ("@docs",))),
        )

    def test_anchored_versus_unanchored(self) -> None:
        self.assertTrue(path_matches("docs/", "src/docs/a.md"))
        self.assertFalse(path_matches("/docs/", "src/docs/a.md"))
        self.assertTrue(path_matches("/docs/", "docs/a.md"))
        self.assertTrue(path_matches("*.js", "a/b/c.js"))
        self.assertFalse(path_matches("/*.js", "a/b/c.js"))
        self.assertFalse(path_matches("build/logs", "src/build/logs/x"))

    def test_globs(self) -> None:
        self.assertTrue(path_matches("docs/*", "docs/a.md"))
        self.assertFalse(path_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(path_matches("a/**/b", "a/x/y/b"))
        self.assertTrue(path_matches("v?.txt", "lib/v1.txt"))

    def test_path_outside_repository_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            path_matches("*", "../x")


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        report = audit_coverage(
            "* @all\n*.py @py\n/src/ @src\n", ["src/a.py", "b.py", "c.txt"]
        )
        self.assertEqual(
            report.effective_owners,
            (("b.py", ("@py",)), ("c.txt", ("@all",)), ("src/a.py", ("@src",))),
        )
        self.assertEqual(report.shadowed, ())


class TestUnownedAndCounts(unittest.TestCase):
    def test_counts_and_percentage(self) -> None:
        report = audit_coverage(
            "*.py @z @a @a\n/vendor/\n", ["b.py", "a.py", "./a.py", "vendor/c.py", "d", "e.py"]
        )
        self.assertEqual(report.unowned, ("d", "vendor/c.py"))
        self.assertEqual(report.owner_counts, (("@a", 3), ("@z", 3)))
        self.assertEqual(report.coverage_percent, 60.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("/src/ @s\n", ["src/a", "src/b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.shadowed, ())

    def test_empty_codeowners(self) -> None:
        report = audit_coverage("", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_result_is_independent_of_file_order(self) -> None:
        content = "* @a\n*.md @b\n"
        self.assertEqual(
            audit_coverage(content, ["x.md", "y"]), audit_coverage(content, ["y", "x.md"])
        )


class TestDeadRules(unittest.TestCase):
    def test_overridden_rule_is_shadowed(self) -> None:
        report = audit_coverage("*.py @py\n/a/ @a\n* @all\n", ["a/x.py", "y.py"])
        self.assertEqual(
            report.shadowed,
            (ShadowedRule(1, "*.py", (3,)), ShadowedRule(2, "/a/", (3,))),
        )

    def test_repeated_pattern_is_shadowed_without_matching_files(self) -> None:
        report = audit_coverage("/a/ @x\n/a/ @y\n", ["b"])
        self.assertEqual(report.shadowed, (ShadowedRule(1, "/a/", (2,)),))

    def test_rule_matching_nothing_is_not_shadowed(self) -> None:
        self.assertEqual(audit_coverage("/none/ @x\n", ["a"]).shadowed, ())


class TestInvalidInput(unittest.TestCase):
    def test_invalid_owners_are_reported_and_line_is_skipped(self) -> None:
        report = audit_coverage("* @ok\n*.md bad @org/\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.md", "bad"), InvalidOwner(2, "*.md", "@org/")),
        )
        self.assertEqual(report.effective_owners, (("a.md", ("@ok",)),))
        self.assertEqual(report.shadowed, ())

    def test_single_string_file_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["/etc/passwd"])


if __name__ == "__main__":
    unittest.main()
