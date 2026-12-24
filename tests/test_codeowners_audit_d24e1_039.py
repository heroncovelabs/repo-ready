import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d24e1_039 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n\\#notes @docs\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py",)), (4, "\\#notes", ("@docs",))],
        )


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n/src/ @src\n", ["src/a.py", "b.py", "c.txt"])
        self.assertEqual(
            dict(report.owners),
            {"b.py": ("@py",), "c.txt": ("@all",), "src/a.py": ("@src",)},
        )

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n")
        self.assertEqual(effective_rule(rules, "src/a.py").owners, ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        report = audit_coverage("* @all\n*.py @py not-a-handle\n", ["a.py"])
        self.assertEqual(dict(report.owners), {"a.py": ("@all",)})
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "*.py", "not-a-handle"),))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("docs/ @docs\n*.md @md\n")
        self.assertIsNotNone(effective_rule(rules[:1], "pkg/docs/guide.txt"))
        self.assertIsNotNone(effective_rule(rules[1:], "a/b/README.md"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertIsNotNone(effective_rule(rules, "docs/guide.txt"))
        self.assertIsNone(effective_rule(rules, "pkg/docs/guide.txt"))

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("/src/*.py @flat\n/lib/**/test_*.py @tests\n")
        self.assertIsNotNone(effective_rule(rules, "src/a.py"))
        self.assertIsNone(effective_rule(rules, "src/pkg/a.py"))
        self.assertIsNotNone(effective_rule(rules, "lib/x/y/test_z.py"))


class TestDeadRules(unittest.TestCase):
    def test_shadowed_and_unmatched_rules(self) -> None:
        content = "*.py @old\n/vendor/ @vendor\n*.py @new\n"
        report = audit_coverage(content, ["a.py", "src/b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3,)),
                DeadRule(2, "/vendor/", "no-match"),
            ),
        )

    def test_partially_overridden_rule_is_live(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_counts(self) -> None:
        content = "/src/ @core @org/team\n/src/gen/ \n*.md docs@example.com\n"
        paths = ["src/a.py", "src/gen/x.py", "README.md", "setup.cfg", "src/a.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.unowned, ("setup.cfg", "src/gen/x.py"))
        self.assertEqual(
            report.owner_counts,
            (("@core", 1), ("@org/team", 1), ("docs@example.com", 1)),
        )
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertFalse(report.ok)

    def test_counts_sorted_by_count_then_owner(self) -> None:
        report = audit_coverage("* @b\n*.py @a\n", ["x.py", "y.txt", "z.txt"])
        self.assertEqual(report.owner_counts, (("@b", 2), ("@a", 1)))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)

    def test_coverage_is_rounded(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_no_files_is_full_coverage(self) -> None:
        report = audit_coverage("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())

    def test_output_is_independent_of_input_order(self) -> None:
        content = "* @all\n/src/ @src\n"
        paths = ["src/b.py", "a.txt", "src/a.py"]
        self.assertEqual(audit_coverage(content, paths), audit_coverage(content, paths[::-1]))


if __name__ == "__main__":
    unittest.main()
