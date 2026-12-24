import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    pattern_matches,
    resolve_file_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# head\n\n*.py @py  # trailing\n/docs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
            ),
        )


class TestPatterns(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(pattern_matches("docs/", "src/docs/a.md"))
        self.assertFalse(pattern_matches("/docs/", "src/docs/a.md"))
        self.assertTrue(pattern_matches("/docs/", "docs/a.md"))
        self.assertTrue(pattern_matches("*.js", "a/b.js"))
        self.assertFalse(pattern_matches("/*.js", "a/b.js"))

    def test_directory_prefix_and_wildcards(self) -> None:
        self.assertTrue(pattern_matches("build/logs", "build/logs/x/y"))
        self.assertFalse(pattern_matches("docs/*", "docs/a/b.md"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b"))
        self.assertTrue(pattern_matches("v?.txt", "v1.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins_in_path_order(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(
            resolve_file_owners(content, ["src/a.py", "b.py", "c.md"]),
            (("b.py", ("@py",)), ("c.md", ("@all",)), ("src/a.py", ("@src",))),
        )

    def test_reversed_order_changes_winner(self) -> None:
        self.assertEqual(
            resolve_file_owners("/src/ @src\n* @all\n", ["src/a"]),
            (("src/a", ("@all",)),),
        )


class TestDeadRules(unittest.TestCase):
    def test_shadowed_and_unmatched_are_distinct(self) -> None:
        report = audit_coverage("*.py @py\n*.go @go\n* @all\n", ["a.py"])
        self.assertEqual([rule.line for rule in report.shadowed_rules], [1])
        self.assertEqual([rule.line for rule in report.unmatched_rules], [2])

    def test_partially_overridden_rule_is_alive(self) -> None:
        report = audit_coverage("/src/ @a\n/src/gen/ @b\n", ["src/x", "src/gen/y"])
        self.assertEqual(report.shadowed_rules, ())
        self.assertEqual(report.unmatched_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_line_is_reported_and_skipped(self) -> None:
        report = audit_coverage("* @all\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(2, "bad"), InvalidOwner(2, "@org/"))
        )
        self.assertEqual(report.file_owners, (("a.md", ("@all",)),))
        self.assertEqual(report.shadowed_rules, ())
        self.assertEqual(report.unmatched_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_counts_and_percentage(self) -> None:
        content = "*.py @zed @amy @amy\n/vendor/\n"
        report = audit_coverage(content, ["b.py", "a.py", "./a.py", "vendor/c.py", "R.md"])
        self.assertEqual(report.unowned, ("R.md", "vendor/c.py"))
        self.assertEqual(report.owner_file_counts, (("@amy", 2), ("@zed", 2)))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("/src/ @s\n", ["src/a", "src/b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_input_order_does_not_change_report(self) -> None:
        content = "* @b @a\n"
        self.assertEqual(
            audit_coverage(content, ["x", "y"]), audit_coverage(content, ["y", "x"])
        )

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, ())
        self.assertEqual([rule.line for rule in report.unmatched_rules], [1])

    def test_empty_codeowners(self) -> None:
        report = audit_coverage("", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.coverage_percent, 0.0)


class TestErrors(unittest.TestCase):
    def test_single_string_file_list(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")

    def test_non_file_paths(self) -> None:
        for path in ("", ".", "../x", "/etc/passwd"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("* @a\n", [path])


if __name__ == "__main__":
    unittest.main()
