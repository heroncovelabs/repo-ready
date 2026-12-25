import unittest

from repo_ready.codeowners_audit_d25o4_109 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_owners,
    parse_codeowners,
)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing comment\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0].line, rules[0].pattern, rules[0].owners), (3, "*.py", ("@py",)))


class TestEffectiveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/ @src\n")
        owners = effective_owners(rules, ["README.md", "tool.py", "src/app.py"])
        self.assertEqual(
            owners,
            {"README.md": ("@all",), "src/app.py": ("@src",), "tool.py": ("@py",)},
        )

    def test_earlier_specific_rule_loses_to_later_general_rule(self) -> None:
        rules = parse_codeowners("src/ @src\n* @all\n")
        self.assertEqual(effective_owners(rules, ["src/app.py"]), {"src/app.py": ("@all",)})

    def test_anchored_vs_unanchored_patterns(self) -> None:
        rules = parse_codeowners("docs/ @any-depth\n/build/ @root-only\n")
        owners = effective_owners(rules, ["docs/a.md", "pkg/docs/b.md", "build/x", "pkg/build/y"])
        self.assertEqual(owners["docs/a.md"], ("@any-depth",))
        self.assertEqual(owners["pkg/docs/b.md"], ("@any-depth",))
        self.assertEqual(owners["build/x"], ("@root-only",))
        self.assertEqual(owners["pkg/build/y"], ())

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("docs/*.md @docs\n/src/**/test_?.py @qa\n")
        owners = effective_owners(
            rules, ["docs/a.md", "docs/sub/b.md", "src/a/b/test_x.py", "src/test_y.py"]
        )
        self.assertEqual(owners["docs/a.md"], ("@docs",))
        self.assertEqual(owners["docs/sub/b.md"], ())
        self.assertEqual(owners["src/a/b/test_x.py"], ("@qa",))
        self.assertEqual(owners["src/test_y.py"], ("@qa",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("*.py @py\n/vendor/\n", ["a.py", "b.txt", "vendor/c.py"])
        self.assertEqual(report.unowned, ("b.txt", "vendor/c.py"))
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertFalse(report.ok)

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "src/app.py @alice\nsrc/ @team\n*.go @gophers\n"
        report = audit_ownership(content, ["src/app.py", "src/lib.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "src/app.py", "shadowed", (2,)),
                DeadRule(3, "*.go", "unmatched"),
            ),
        )

    def test_invalid_owner_line_is_reported_and_ignored(self) -> None:
        report = audit_ownership("* @good\n*.py @bad_handle @ok\n", ["x.py"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "*.py", "@bad_handle"),))
        self.assertEqual(report.owners, (("x.py", ("@good",)),))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @alice @org/team\ndocs/ dev@example.com\n"
        paths = ["docs/b.md", "a.py", "docs/a.md", "b.py", "a.py"]
        report = audit_ownership(content, paths)
        self.assertEqual(
            report.owner_counts,
            (("@alice", 2), ("@org/team", 2), ("dev@example.com", 2)),
        )
        self.assertEqual(report, audit_ownership(content, reversed(paths)))
        self.assertEqual(report.coverage_percent, 100.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
