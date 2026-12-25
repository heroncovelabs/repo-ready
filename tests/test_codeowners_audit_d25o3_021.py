import unittest

from repo_ready.codeowners_audit_d25o3_021 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_trailing_comments(self) -> None:
        rules = parse_codeowners("# header\n\n/docs/ @docs  # writers\n*.py @py\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "/docs/", ("@docs",)), (4, "*.py", ("@py",))],
        )


class TestEffectiveOwners(unittest.TestCase):
    def owners(self, content: str, paths: list[str]) -> dict[str, tuple[str, ...]]:
        return effective_owners(parse_codeowners(content), paths)

    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/ @src\n"
        self.assertEqual(
            self.owners(content, ["README.md", "tools/x.py", "src/app.py"]),
            {
                "README.md": ("@everyone",),
                "src/app.py": ("@src",),
                "tools/x.py": ("@py",),
            },
        )

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n"
        self.assertEqual(self.owners(content, ["src/app.py"]), {"src/app.py": ("@py",)})

    def test_anchored_vs_unanchored(self) -> None:
        content = "/build/ @root-build\nlogs/ @any-logs\n"
        result = self.owners(
            content, ["build/a", "pkg/build/b", "logs/c", "pkg/logs/d"]
        )
        self.assertEqual(result["build/a"], ("@root-build",))
        self.assertEqual(result["pkg/build/b"], ())
        self.assertEqual(result["logs/c"], ("@any-logs",))
        self.assertEqual(result["pkg/logs/d"], ("@any-logs",))

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/test_*.py @qa\n"
        result = self.owners(content, ["docs/a.md", "docs/deep/b.md", "x/y/test_z.py"])
        self.assertEqual(result["docs/a.md"], ("@docs",))
        self.assertEqual(result["docs/deep/b.md"], ())
        self.assertEqual(result["x/y/test_z.py"], ("@qa",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @team\n*.py not-a-handle\n"
        self.assertEqual(self.owners(content, ["a.py"]), {"a.py": ("@team",)})


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_paths_and_coverage(self) -> None:
        report = audit_coverage("/src/ @src\n/docs/\n", ["src/a.py", "docs/x.md", "setup.py"])
        self.assertEqual(report.unowned, ("docs/x.md", "setup.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @py\n/vendor/ @vendor\n* @all\n"
        report = audit_coverage(content, ["a.py", "b.md"])
        rules = report.rules
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (3,)),
                DeadRule(rules[1], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("*.py @ok bad@ @-nope\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*.py", "bad@"), InvalidOwner(1, "*.py", "@-nope")),
        )
        self.assertEqual(report.unowned, ("a.py",))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @py @a\n"
        paths = ["z.py", "y.md", "x.py", "./y.md"]
        report = audit_coverage(content, paths)
        self.assertEqual(list(report.owners), ["x.py", "y.md", "z.py"])
        self.assertEqual(
            list(report.owner_counts.items()), [("@a", 3), ("@py", 2), ("@b", 1)]
        )
        self.assertEqual(audit_coverage(content, reversed(paths)), report)


if __name__ == "__main__":
    unittest.main()
