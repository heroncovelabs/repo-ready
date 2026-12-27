import unittest

from repo_ready.codeowners_audit_d27o9a_084 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    resolve_effective_owners,
)

FILES = [
    "README.md",
    "src/app.py",
    "src/util/helpers.py",
    "docs/index.md",
    "docs/api/ref.md",
    "build/docs/out.md",
    "scripts/run.sh",
]


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n\\#odd @hash\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules],
                         [(3, "*.py", ("@py",)), (4, "\\#odd", ("@hash",))])


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n/src/util/ @util\n")
        owners = resolve_effective_owners(rules, FILES)
        self.assertEqual(owners["README.md"], ("@default",))
        self.assertEqual(owners["src/app.py"], ("@py",))
        self.assertEqual(owners["src/util/helpers.py"], ("@util",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        rules = parse_codeowners("/src/util/ @util\n*.py @py\n")
        owners = resolve_effective_owners(rules, ["src/util/helpers.py"])
        self.assertEqual(owners, {"src/util/helpers.py": ("@py",)})

    def test_rule_without_owners_unowns_matching_files(self) -> None:
        rules = parse_codeowners("* @default\n/scripts/\n")
        owners = resolve_effective_owners(rules, FILES)
        self.assertEqual(owners["scripts/run.sh"], ())
        self.assertEqual(owners["README.md"], ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        owners = resolve_effective_owners(parse_codeowners("docs/ @docs\n"), FILES)
        self.assertEqual(owners["docs/index.md"], ("@docs",))
        self.assertEqual(owners["build/docs/out.md"], ("@docs",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        owners = resolve_effective_owners(parse_codeowners("/docs/ @docs\n"), FILES)
        self.assertEqual(owners["docs/api/ref.md"], ("@docs",))
        self.assertEqual(owners["build/docs/out.md"], ())

    def test_single_star_does_not_cross_directories(self) -> None:
        owners = resolve_effective_owners(parse_codeowners("docs/* @docs\n"), FILES)
        self.assertEqual(owners["docs/index.md"], ("@docs",))
        self.assertEqual(owners["docs/api/ref.md"], ())

    def test_double_star_spans_directories(self) -> None:
        owners = resolve_effective_owners(parse_codeowners("src/**/*.py @py\n"), FILES)
        self.assertEqual(owners["src/app.py"], ("@py",))
        self.assertEqual(owners["src/util/helpers.py"], ("@py",))


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_is_reported_with_overriding_lines(self) -> None:
        report = audit_coverage("/src/util/ @util\n*.py @py\n* @all\n", FILES)
        self.assertIn(DeadRule(1, "/src/util/", "shadowed", (3,)), report.dead_rules)
        self.assertIn(DeadRule(2, "*.py", "shadowed", (3,)), report.dead_rules)

    def test_unmatched_rule_is_dead(self) -> None:
        report = audit_coverage("* @all\n*.go @go\n", FILES)
        self.assertEqual(report.dead_rules, (DeadRule(2, "*.go", "unmatched"),))

    def test_partially_overridden_rule_is_live(self) -> None:
        report = audit_coverage("*.md @md\n/docs/ @docs\n", FILES)
        self.assertEqual(report.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_handles_are_reported_and_rule_ignored(self) -> None:
        report = audit_coverage("* @all\n*.sh @ops bad_handle\n", FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "*.sh", "bad_handle"),))
        self.assertEqual(report.owners["scripts/run.sh"], ("@all",))

    def test_teams_and_emails_are_valid(self) -> None:
        report = audit_coverage("* @org/team dev@example.com\n", FILES)
        self.assertEqual(report.invalid_owners, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_percentage(self) -> None:
        report = audit_coverage("*.py @py\n/docs/ @docs\n", FILES)
        self.assertEqual(report.unowned, ("README.md", "build/docs/out.md", "scripts/run.sh"))
        self.assertEqual(report.coverage_percent, 57.14)
        self.assertFalse(report.ok)

    def test_owner_counts_are_sorted_by_count_then_owner(self) -> None:
        report = audit_coverage("* @all\n*.py @py @all\n/docs/ @docs\n", FILES)
        self.assertEqual(report.owner_counts, (("@all", 5), ("@docs", 2), ("@py", 2)))

    def test_report_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.md @b\n"
        first = audit_coverage(content, FILES)
        second = audit_coverage(content, list(reversed(FILES)) + ["./README.md"])
        self.assertEqual(first, second)
        self.assertEqual(list(first.owners), sorted(FILES))

    def test_full_coverage_and_empty_file_list(self) -> None:
        self.assertTrue(audit_coverage("* @all\n", FILES).ok)
        self.assertEqual(audit_coverage("* @all\n", FILES).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
