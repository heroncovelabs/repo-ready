import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d26o8a_157 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return audit_coverage(content, [path]).owners[path]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.py @py\nsrc/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_reordering_changes_winner(self) -> None:
        content = "src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @default\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@default",))

    def test_empty_owner_list_unowns_matches(self) -> None:
        content = "* @default\n/generated/\n"
        self.assertEqual(owners_of(content, "generated/out.txt"), ())

    def test_effective_rule_reports_line(self) -> None:
        rules = parse_codeowners("# comment\n* @a\n*.md @b\n")
        rule = effective_rule(rules, "docs/guide.md")
        self.assertIsNotNone(rule)
        assert rule is not None
        self.assertEqual(rule.line, 3)
        self.assertIsNone(effective_rule(parse_codeowners("*.md @b\n"), "a.py"))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build/ @ops\n"
        self.assertEqual(owners_of(content, "build/x.o"), ("@ops",))
        self.assertEqual(owners_of(content, "pkg/build/x.o"), ("@ops",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/build/ @ops\n"
        self.assertEqual(owners_of(content, "build/x.o"), ("@ops",))
        self.assertEqual(owners_of(content, "pkg/build/x.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        content = "docs/api @docs\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "/src/**/test_*.py @qa\n"
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "lib/test_c.py"), ())


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_lists_overriding_lines(self) -> None:
        content = "*.py @py\nsrc/ @src\n/tests/ @qa\n"
        report = audit_coverage(content, ["src/a.py", "tests/test_a.py", "README.md"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", "shadowed", (2, 3)),))

    def test_rule_matching_nothing_is_unmatched(self) -> None:
        content = "* @default\n/vendor/ @ops\n"
        report = audit_coverage(content, ["a.txt"])
        self.assertEqual(report.dead_rules, (DeadRule(2, "/vendor/", "unmatched"),))

    def test_partially_overridden_rule_is_live(self) -> None:
        content = "*.py @py\nsrc/ @src\n"
        report = audit_coverage(content, ["src/a.py", "setup.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_rules_are_reported_not_dead(self) -> None:
        content = "* @ok\n*.md @-bad dev@example.com @org/team bad@\n"
        report = audit_coverage(content, ["a.md"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.md", "@-bad"), InvalidOwner(2, "*.md", "bad@")),
        )


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_percentage(self) -> None:
        content = "# owners\n/src/ @dev\n*.md @docs @dev\n"
        report = audit_coverage(
            content, ["src/a.py", "README.md", "Makefile", "scripts/run.sh", "src/a.py"]
        )
        self.assertEqual(report.total, 4)
        self.assertEqual(report.unowned, ("Makefile", "scripts/run.sh"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_per_owner_counts_are_deterministic(self) -> None:
        content = "* @b\n*.md @a @b\n/lib/ @c\n"
        files = ["x.txt", "lib/y.py", "notes.md", "z.cfg"]
        report = audit_coverage(content, files)
        self.assertEqual(list(report.owner_counts.items()), [("@b", 3), ("@a", 1), ("@c", 1)])
        self.assertEqual(report, audit_coverage(content, reversed(files)))
        self.assertEqual(list(report.owners), sorted(files))

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_no_files_is_full_coverage(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
