import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_owners,
    parse_codeowners,
)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py # trailing comment\n/docs/ @docs\n")
        self.assertEqual(
            [(r.line, r.pattern, r.owners) for r in rules],
            [(3, "*.py", ("@py",)), (4, "/docs/", ("@docs",))],
        )


class TestEffectiveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\nsrc/ @src\n")
        owners = effective_owners(rules, ["README.md", "tool.py", "src/app.py"])
        self.assertEqual(owners, {"README.md": ("@default",), "src/app.py": ("@src",), "tool.py": ("@py",)})

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        rules = parse_codeowners("src/ @src\n* @default\n")
        self.assertEqual(effective_owners(rules, ["src/app.py"]), {"src/app.py": ("@default",)})

    def test_anchored_vs_unanchored_patterns(self) -> None:
        rules = parse_codeowners("/build/ @root-build\nlogs/ @any-logs\n")
        owners = effective_owners(rules, ["build/a", "pkg/build/b", "logs/x", "pkg/logs/y"])
        self.assertEqual(
            owners,
            {
                "build/a": ("@root-build",),
                "logs/x": ("@any-logs",),
                "pkg/build/b": (),
                "pkg/logs/y": ("@any-logs",),
            },
        )

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("docs/* @docs\n**/test_?.py @qa\n")
        owners = effective_owners(rules, ["docs/a.md", "docs/deep/b.md", "x/y/test_1.py", "test_10.py"])
        self.assertEqual(owners["docs/a.md"], ("@docs",))
        self.assertEqual(owners["docs/deep/b.md"], ())
        self.assertEqual(owners["x/y/test_1.py"], ("@qa",))
        self.assertEqual(owners["test_10.py"], ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("src/ @src\nempty/\n", ["src/a.py", "empty/x", "README.md", "src/a.py"])
        self.assertEqual(report.unowned, ("README.md", "empty/x"))
        self.assertEqual(report.total, 3)
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership("* @a\n", []).coverage_percent, 100.0)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        report = audit_ownership("*.py @py\n/vendor/ @vendor\n* @all\n", ["a.py", "b.md"])
        self.assertEqual(
            report.dead_rules,
            (DeadRule(1, "*.py", "shadowed", (3,)), DeadRule(2, "/vendor/", "unmatched")),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_ownership("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported_and_line_is_skipped(self) -> None:
        report = audit_ownership("* @all\n*.py @ok bad-handle @-x\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.py", "bad-handle"), InvalidOwner(2, "*.py", "@-x")),
        )
        self.assertEqual(report.owners, {"a.py": ("@all",)})
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @a dev@example.com\nlib/ @a @a\n"
        report = audit_ownership(content, ["z.py", "lib/m.c", "x.md", "y.md"])
        self.assertEqual(report.owner_counts, (("@a", 4), ("@b", 2), ("dev@example.com", 1)))
        self.assertEqual(report.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
