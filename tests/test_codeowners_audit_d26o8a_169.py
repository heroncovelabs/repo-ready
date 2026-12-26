import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d26o8a_169 import (
    DeadRule,
    InvalidHandle,
    audit_ownership,
    resolve_effective_rule,
)

FILES = (
    "README.md",
    "src/app.py",
    "src/util/helpers.py",
    "docs/guide.md",
    "docs/api/index.md",
    "build/out.txt",
    "tools/build/run.sh",
)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        report = audit_ownership("* @all\n*.py @py\nsrc/util/ @util\n", FILES)
        self.assertEqual(report.owners["src/app.py"], ("@py",))
        self.assertEqual(report.owners["src/util/helpers.py"], ("@util",))
        self.assertEqual(report.owners["README.md"], ("@all",))

    def test_reordering_changes_the_winner(self) -> None:
        report = audit_ownership("src/util/ @util\n*.py @py\n", FILES)
        self.assertEqual(report.owners["src/util/helpers.py"], ("@py",))

    def test_rule_without_owners_unassigns_paths(self) -> None:
        report = audit_ownership("* @all\ndocs/api/\n", FILES)
        self.assertEqual(report.owners["docs/api/index.md"], ())
        self.assertEqual(report.owners["docs/guide.md"], ("@all",))

    def test_comments_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n*.md @docs  # trailing @ignored\n")
        rule = resolve_effective_rule(rules, "docs/guide.md")
        self.assertIsNotNone(rule)
        self.assertEqual(rule.owners, ("@docs",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        report = audit_ownership("build/ @builders\n", FILES)
        self.assertEqual(report.owners["build/out.txt"], ("@builders",))
        self.assertEqual(report.owners["tools/build/run.sh"], ("@builders",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        report = audit_ownership("/build/ @builders\n", FILES)
        self.assertEqual(report.owners["build/out.txt"], ("@builders",))
        self.assertEqual(report.owners["tools/build/run.sh"], ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        report = audit_ownership("docs/* @docs\n", FILES)
        self.assertEqual(report.owners["docs/guide.md"], ("@docs",))
        self.assertEqual(report.owners["docs/api/index.md"], ())

    def test_double_star_spans_directories(self) -> None:
        report = audit_ownership("docs/**/*.md @docs\n", FILES)
        self.assertEqual(report.owners["docs/guide.md"], ("@docs",))
        self.assertEqual(report.owners["docs/api/index.md"], ("@docs",))


class TestDeadRules(unittest.TestCase):
    def test_shadowed_and_unmatched_rules(self) -> None:
        report = audit_ownership("*.py @py\n* @all\n*.rs @rust\n", FILES)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(1, "*.py", "shadowed"), DeadRule(3, "*.rs", "unmatched")),
        )

    def test_partially_overridden_rule_is_live(self) -> None:
        report = audit_ownership("*.py @py\nsrc/util/ @util\n", FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_handles_are_reported_and_line_is_skipped(self) -> None:
        report = audit_ownership("* @all\n*.md @ok bad-handle @-nope\n", FILES)
        self.assertEqual(
            report.invalid_handles,
            (InvalidHandle(2, "bad-handle"), InvalidHandle(2, "@-nope")),
        )
        self.assertEqual(report.owners["README.md"], ("@all",))
        self.assertEqual(report.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("src/ @dev @org/core\n*.md @docs\n", FILES)
        self.assertEqual(report.unowned, ("build/out.txt", "tools/build/run.sh"))
        self.assertEqual(report.coverage_percent, 71.43)

    def test_owner_counts_are_sorted_by_count_then_name(self) -> None:
        report = audit_ownership("src/ @dev @org/core\n*.md @docs\n", FILES)
        self.assertEqual(
            report.owner_counts,
            (("@docs", 3), ("@dev", 2), ("@org/core", 2)),
        )

    def test_results_are_independent_of_input_order(self) -> None:
        content = "* @all\n/docs/ @docs\n"
        forward = audit_ownership(content, FILES)
        backward = audit_ownership(content, reversed(FILES + FILES))
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward.owners), sorted(FILES))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_ownership("# nothing yet\n", FILES)
        self.assertEqual(report.unowned, tuple(sorted(FILES)))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
