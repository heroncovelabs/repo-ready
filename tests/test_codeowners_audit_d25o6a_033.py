import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_d25o6a_033 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        report = audit_coverage(
            "* @everyone\n*.py @py\nsrc/legacy/ @legacy\n",
            ["README.md", "src/app.py", "src/legacy/old.py"],
        )
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@everyone",),
                "src/app.py": ("@py",),
                "src/legacy/old.py": ("@legacy",),
            },
        )

    def test_order_reversal_changes_winner(self) -> None:
        report = audit_coverage("src/legacy/ @legacy\n*.py @py\n", ["src/legacy/old.py"])
        self.assertEqual(report.owners, {"src/legacy/old.py": ("@py",)})

    def test_comments_and_ownerless_rule(self) -> None:
        report = audit_coverage(
            "# owners\n* @everyone  # default\n/generated/\n",
            ["main.c", "generated/out.c"],
        )
        self.assertEqual(report.owners["main.c"], ("@everyone",))
        self.assertEqual(report.unowned, ("generated/out.c",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        report = audit_coverage("docs/ @docs\n", ["docs/a.md", "pkg/docs/b.md"])
        self.assertEqual(report.unowned, ())

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        report = audit_coverage("/docs/ @docs\n", ["docs/a.md", "pkg/docs/b.md"])
        self.assertEqual(report.unowned, ("pkg/docs/b.md",))

    def test_glob_wildcards(self) -> None:
        report = audit_coverage(
            "docs/*.md @docs\nsrc/**/test_?.py @qa\n",
            ["docs/a.md", "docs/sub/b.md", "src/x/y/test_1.py", "src/test_10.py"],
        )
        self.assertEqual(report.unowned, ("docs/sub/b.md", "src/test_10.py"))


class TestDeadRulesAndInvalidOwners(unittest.TestCase):
    def test_shadowed_and_unmatched_rules(self) -> None:
        report = audit_coverage(
            "*.js @web\nlib/ @lib\n*.go @go\nlib/*.js @frontend\n",
            ["lib/a.js", "lib/b.js", "main.py"],
        )
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(CodeownersRule(1, "*.js", ("@web",)), "shadowed", (4,)),
                DeadRule(CodeownersRule(2, "lib/", ("@lib",)), "shadowed", (4,)),
                DeadRule(CodeownersRule(3, "*.go", ("@go",)), "unmatched"),
            ),
        )

    def test_invalid_owner_rule_is_ignored(self) -> None:
        report = audit_coverage("* @team\n*.py @bad_name not-an-owner\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "@bad_name"), InvalidOwner(2, "not-an-owner")),
        )
        self.assertEqual(report.owners, {"a.py": ("@team",)})
        self.assertEqual(report.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_owner_counts_and_percentage(self) -> None:
        report = audit_coverage(
            "*.py @py @org/core\n*.md dev@example.com @org/core\n",
            ["b.py", "a.py", "a.py", "README.md", "Makefile"],
        )
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(
            report.owner_counts,
            (("@org/core", 3), ("@py", 2), ("dev@example.com", 1)),
        )
        self.assertEqual(report.coverage_percent, 75.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @x\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing here\n", ["b", "a"])
        self.assertEqual(report.unowned, ("a", "b"))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
