import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d25o2_097 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        audit = audit_coverage("* @all\n*.py @py\n/src/ @src\n", ["src/a.py", "b.py", "c.md"])
        self.assertEqual(
            audit.owners, {"b.py": ("@py",), "c.md": ("@all",), "src/a.py": ("@src",)}
        )

    def test_rule_order_changes_the_winner(self) -> None:
        audit = audit_coverage("/src/ @src\n*.py @py\n", ["src/a.py"])
        self.assertEqual(audit.owners["src/a.py"], ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(effective_rule(rules, "a.py"), rules[0])


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        audit = audit_coverage("docs/ @docs\nbuild @build\n", ["docs/a.md", "x/build/y.o"])
        self.assertEqual(audit.unowned, ())
        self.assertEqual(audit.owners["x/build/y.o"], ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        audit = audit_coverage("/build/ @build\n", ["build/a.o", "x/build/b.o"])
        self.assertEqual(audit.owners["build/a.o"], ("@build",))
        self.assertEqual(audit.unowned, ("x/build/b.o",))

    def test_inner_slash_anchors_pattern(self) -> None:
        audit = audit_coverage("docs/api @api\n", ["docs/api/x.md", "v1/docs/api/y.md"])
        self.assertEqual(audit.unowned, ("v1/docs/api/y.md",))

    def test_glob_wildcards(self) -> None:
        audit = audit_coverage("/src/*.py @py\n**/test_?.py @qa\n", [
            "src/a.py",
            "src/pkg/b.py",
            "lib/tests/test_x.py",
        ])
        self.assertEqual(audit.owners["src/a.py"], ("@py",))
        self.assertEqual(audit.owners["lib/tests/test_x.py"], ("@qa",))
        self.assertEqual(audit.unowned, ("src/pkg/b.py",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self) -> None:
        content = "# owners\n/src/*.py @old\n/src/ @src\n"
        audit = audit_coverage(content, ["src/a.py", "src/b.py"])
        rule = parse_codeowners(content)[0]
        self.assertEqual(audit.dead_rules, (DeadRule(rule, "shadowed", (3,)),))

    def test_rule_matching_nothing_is_unmatched(self) -> None:
        audit = audit_coverage("* @all\n*.rs @rust\n", ["a.py"])
        self.assertEqual([(d.rule.pattern, d.reason) for d in audit.dead_rules], [
            ("*.rs", "unmatched"),
        ])

    def test_partially_overridden_rule_is_live(self) -> None:
        audit = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(audit.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_reports_each_malformed_handle(self) -> None:
        audit = audit_coverage("* @ok bad @-nope @org/team dev@example.com\n", ["a"])
        self.assertEqual(
            audit.invalid_owners, (InvalidOwner(1, "*", "bad"), InvalidOwner(1, "*", "@-nope"))
        )
        self.assertEqual(audit.unowned, ("a",))


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_percentage(self) -> None:
        audit = audit_coverage("*.py @py # python\n/vendor/\n", [
            "a.py",
            "vendor/lib.py",
            "README.md",
        ])
        self.assertEqual(audit.unowned, ("README.md", "vendor/lib.py"))
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_per_owner_counts_are_sorted_and_deduplicated(self) -> None:
        audit = audit_coverage("* @zed @amy\n*.md @amy @amy\n", ["b", "a", "a", "c.md"])
        self.assertEqual(list(audit.owner_file_counts.items()), [("@amy", 3), ("@zed", 2)])
        self.assertEqual(list(audit.owners), ["a", "b", "c.md"])
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_coverage("* @all\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
