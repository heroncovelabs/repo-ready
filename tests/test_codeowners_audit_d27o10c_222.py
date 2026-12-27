import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d27o10c_222 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(effective_rule(rules, "src/app.py").owners, ("@src",))
        self.assertEqual(effective_rule(rules, "lib/app.py").owners, ("@py",))
        self.assertEqual(effective_rule(rules, "README.md").owners, ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n")
        self.assertEqual(effective_rule(rules, "src/app.py").owners, ("@py",))

    def test_rule_with_invalid_owner_never_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py bad-handle\n")
        self.assertEqual(effective_rule(rules, "app.py").owners, ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("build/ @build\n")
        self.assertEqual(effective_rule(rules, "pkg/build/out.txt").owners, ("@build",))

    def test_inner_slash_anchors_at_root(self) -> None:
        rules = parse_codeowners("src/lib @lib\n")
        self.assertEqual(effective_rule(rules, "src/lib/a.py").owners, ("@lib",))
        self.assertIsNone(effective_rule(rules, "pkg/src/lib/a.py"))

    def test_leading_slash_anchors_at_root(self) -> None:
        rules = parse_codeowners("/build @build\n")
        self.assertEqual(effective_rule(rules, "build/out.txt").owners, ("@build",))
        self.assertIsNone(effective_rule(rules, "pkg/build/out.txt"))

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("docs/* @docs\nsrc/**/test_*.py @qa\n")
        self.assertEqual(effective_rule(rules, "docs/a.md").owners, ("@docs",))
        self.assertIsNone(effective_rule(rules, "docs/sub/a.md"))
        self.assertEqual(effective_rule(rules, "src/a/b/test_x.py").owners, ("@qa",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "# owners\n/src/ @core\n*.md @docs  # docs team\n",
            ["src/a.py", "README.md", "setup.cfg", "tools/run.sh", "src/a.py"],
        )
        self.assertEqual(report.unowned, ("setup.cfg", "tools/run.sh"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(
            report.owners,
            (
                ("README.md", ("@docs",)),
                ("setup.cfg", ()),
                ("src/a.py", ("@core",)),
                ("tools/run.sh", ()),
            ),
        )

    def test_rule_without_owners_leaves_files_unowned(self) -> None:
        report = audit_coverage("* @all\n/vendor/\n", ["vendor/lib.c", "main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))

    def test_coverage_rounds_and_handles_empty_repo(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @src\n/missing/ @ghost\n* @all\n"
        report = audit_coverage(content, ["src/a.py", "b.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @src\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(
            "* @ok @org/team dev@example.com\n*.py nobody @-bad\n", ["a.py"]
        )
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nobody"), InvalidOwner(2, "@-bad")),
        )
        self.assertEqual(report.owners, (("a.py", ("@ok", "@org/team", "dev@example.com")),))

    def test_owner_counts_are_deterministic(self) -> None:
        report = audit_coverage(
            "* @b @a\n/docs/ @docs @a\n",
            ["docs/x.md", "docs/y.md", "main.c", "lib.c"],
        )
        self.assertEqual(report.owner_counts, (("@a", 4), ("@b", 2), ("@docs", 2)))


if __name__ == "__main__":
    unittest.main()
