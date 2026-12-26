import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_d26o8a_097 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_rule,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_directories_and_globs(self) -> None:
        rules = parse_codeowners(
            "# owners\n\n*.py @py  # inline\n/docs/ @org/docs\nsrc/**/*.js dev@example.com\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
                CodeownersRule(5, "src/**/*.js", ("dev@example.com",)),
            ),
        )


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        report = audit_ownership("* @all\n*.py @py\n", ["app.py", "README.md"])
        self.assertEqual(report.owners, {"README.md": ("@all",), "app.py": ("@py",)})

    def test_earlier_rule_does_not_override_later(self) -> None:
        report = audit_ownership("*.py @py\n* @all\n", ["app.py"])
        self.assertEqual(report.owners, {"app.py": ("@all",)})

    def test_invalid_rule_is_skipped(self) -> None:
        rules = parse_codeowners("*.py @py\n*.py not-a-handle\n")
        self.assertEqual(effective_rule(rules, "app.py"), rules[0])


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        report = audit_ownership("build/ @ci\n", ["build/a.txt", "pkg/build/b.txt"])
        self.assertEqual(report.unowned, ())

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        report = audit_ownership("/build/ @ci\n", ["build/a.txt", "pkg/build/b.txt"])
        self.assertEqual(report.owners["build/a.txt"], ("@ci",))
        self.assertEqual(report.unowned, ("pkg/build/b.txt",))

    def test_nested_pattern_is_anchored(self) -> None:
        report = audit_ownership("docs/api @api\n", ["docs/api/x.md", "src/docs/api/y.md"])
        self.assertEqual(report.unowned, ("src/docs/api/y.md",))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_dead(self) -> None:
        report = audit_ownership("*.py @old\nsrc/ @new\n", ["src/a.py", "src/b.py"])
        rule = CodeownersRule(1, "*.py", ("@old",))
        self.assertEqual(report.dead_rules, (DeadRule(rule, (2,)),))

    def test_rule_matching_nothing_is_dead(self) -> None:
        report = audit_ownership("*.rs @rust\n* @all\n", ["main.py"])
        rule = CodeownersRule(1, "*.rs", ("@rust",))
        self.assertEqual(report.dead_rules, (DeadRule(rule, ()),))

    def test_partially_shadowed_rule_is_alive(self) -> None:
        report = audit_ownership("*.py @py\nsrc/ @src\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("*.py @py\n", ["a.py", "b.md", "c.txt"])
        self.assertEqual(report.unowned, ("b.md", "c.txt"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_rule_without_owners_unowns_files(self) -> None:
        report = audit_ownership("* @all\n/vendor/\n", ["vendor/lib.c", "main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership("* @all\n", []).coverage_percent, 100.0)

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b\n*.py @a @b\n"
        files = ["z.py", "y.py", "x.md", "y.py"]
        report = audit_ownership(content, files)
        self.assertEqual(report.owner_counts, {"@b": 3, "@a": 2})
        self.assertEqual(list(report.owner_counts), ["@b", "@a"])
        self.assertEqual(report, audit_ownership(content, reversed(files)))


class TestInvalidOwners(unittest.TestCase):
    def test_reports_each_invalid_handle(self) -> None:
        report = audit_ownership("* @ok bad @-nope\n", ["a.txt"])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(1, "bad"), InvalidOwner(1, "@-nope"))
        )
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.dead_rules, ())


if __name__ == "__main__":
    unittest.main()
