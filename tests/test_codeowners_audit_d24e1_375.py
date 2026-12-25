import unittest

from repo_ready.codeowners_audit_d24e1_375 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    match_pattern,
)


class TestMatchPattern(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/a.o"))
        self.assertFalse(match_pattern("/build/", "src/build/a.o"))
        self.assertTrue(match_pattern("build/", "src/build/a.o"))
        self.assertTrue(match_pattern("src/build", "src/build/a.o"))
        self.assertFalse(match_pattern("src/build", "lib/src/build/a.o"))

    def test_directory_prefix_does_not_match_file_or_sibling(self) -> None:
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("/docs/", "docs-old/a.md"))

    def test_globs(self) -> None:
        self.assertTrue(match_pattern("*.py", "a/b/c.py"))
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/api/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/api/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x"))
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("v?.txt", "v10.txt"))

    def test_rejects_paths_outside_repository(self) -> None:
        for path in ("/etc/passwd", "../x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                match_pattern("*", path)


class TestAuditCoverage(unittest.TestCase):
    def test_precedence_counts_and_percentage(self) -> None:
        content = "# owners\n* @all\n*.py @py @org/core  # inline\n/vendor/\n"
        report = audit_coverage(content, ["vendor/x.py", "b.py", "a.md"])
        self.assertEqual(
            report.ownership,
            (
                ("a.md", ("@all",)),
                ("b.py", ("@py", "@org/core")),
                ("vendor/x.py", ()),
            ),
        )
        self.assertEqual(report.unowned, ("vendor/x.py",))
        self.assertEqual(
            report.owner_counts, (("@all", 1), ("@org/core", 1), ("@py", 1))
        )
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.invalid_owners, ())

    def test_dead_rules_report_overriding_lines(self) -> None:
        content = "/src/a.py @a\n/src/b.py @b\n/src/ @src\n"
        report = audit_coverage(content, ["src/a.py", "src/b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "/src/a.py", (3,)),
                DeadRule(2, "/src/b.py", (3,)),
            ),
        )

    def test_repeated_pattern_is_dead_without_matching_files(self) -> None:
        report = audit_coverage("*.go @a\n*.go @b\n", [])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.go", (2,)),))

    def test_partially_overridden_and_unmatched_rules_are_not_dead(self) -> None:
        content = "* @all\n*.md @docs\n*.rs @rust\n"
        report = audit_coverage(content, ["a.md", "a.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_line_is_reported_and_skipped(self) -> None:
        content = "* @all\n*.md docs @bad_name @ok\n"
        report = audit_coverage(content, ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "docs"), InvalidOwner(2, "@bad_name")),
        )
        self.assertEqual(report.ownership, (("a.md", ("@all",)),))
        self.assertEqual(report.dead_rules, ())

    def test_unowned_when_nothing_matches(self) -> None:
        report = audit_coverage("*.py @py\n", ["z.go", "a.go"])
        self.assertEqual(report.unowned, ("a.go", "z.go"))
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.coverage_percent, 0.0)

    def test_duplicate_paths_and_owners_count_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["x", "./x"])
        self.assertEqual(report.owner_counts, (("@a", 1),))
        self.assertEqual(report.coverage_percent, 100.0)

    def test_result_is_independent_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        self.assertEqual(
            audit_coverage(content, ["b.py", "a"]),
            audit_coverage(content, iter(["a", "b.py"])),
        )

    def test_empty_file_list(self) -> None:
        report = audit_coverage("", [])
        self.assertEqual(report.ownership, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_input_errors(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../a.py"])


if __name__ == "__main__":
    unittest.main()
