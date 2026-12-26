import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d26o7a_157 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    winning_rule,
)

FILES = [
    "README.md",
    "docs/guide.md",
    "docs/api/index.md",
    "src/app/main.py",
    "src/app/util.js",
    "src/lib/core.py",
    "scripts/build.sh",
]


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.md @docs  # inline comment\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].line, 3)
        self.assertEqual(rules[0].owners, ("@docs",))

    def test_directory_prefix_owns_nested_files(self) -> None:
        report = audit_coverage("/src/ @core\n", FILES)
        self.assertEqual(report.owners["src/lib/core.py"], ("@core",))
        self.assertEqual(report.owners["README.md"], ())

    def test_glob_wildcards(self) -> None:
        report = audit_coverage("src/*/*.py @py\ndocs/** @docs\n", FILES)
        self.assertEqual(report.owners["src/app/main.py"], ("@py",))
        self.assertEqual(report.owners["src/app/util.js"], ())
        self.assertEqual(report.owners["docs/api/index.md"], ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n/src/ @core\n*.py @python\n"
        report = audit_coverage(content, FILES)
        self.assertEqual(report.owners["src/app/main.py"], ("@python",))
        self.assertEqual(report.owners["src/app/util.js"], ("@core",))
        self.assertEqual(report.owners["README.md"], ("@everyone",))

    def test_order_reversed_changes_winner(self) -> None:
        report = audit_coverage("*.py @python\n/src/ @core\n", FILES)
        self.assertEqual(report.owners["src/app/main.py"], ("@core",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @core\n*.py bad-owner\n")
        self.assertEqual(winning_rule(rules, "src/app/main.py"), rules[0])

    def test_rule_without_owners_unowns_paths(self) -> None:
        report = audit_coverage("* @core\n/scripts/\n", FILES)
        self.assertIn("scripts/build.sh", report.unowned)


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        report = audit_coverage("app/ @app\n", ["app/a.py", "src/app/main.py"])
        self.assertEqual(report.unowned, ())

    def test_anchored_pattern_matches_root_only(self) -> None:
        report = audit_coverage("/app/ @app\n", ["app/a.py", "src/app/main.py"])
        self.assertEqual(report.unowned, ("src/app/main.py",))

    def test_inner_slash_anchors_pattern(self) -> None:
        report = audit_coverage("api/index.md @api\n", FILES)
        self.assertEqual(report.owners["docs/api/index.md"], ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.md @docs\n/src/ @core\n", FILES)
        self.assertEqual(report.unowned, ("scripts/build.sh",))
        self.assertEqual(report.coverage_percent, 85.71)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @core\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.md @docs\n/vendor/ @vendor\n* @everyone\n"
        report = audit_coverage(content, FILES)
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (3,)),
                DeadRule(rules[1], "no-match"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("/src/ @core\n*.py @python\n", FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok @-bad user@example.com\n*.py @org/team noat\n"
        report = audit_coverage(content, FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "@-bad"), InvalidOwner(2, "noat")),
        )

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @b @a\n*.py @c @a\n"
        report = audit_coverage(content, reversed(FILES + FILES))
        self.assertEqual(report.owner_counts, (("@a", 7), ("@b", 5), ("@c", 2)))
        self.assertEqual(report, audit_coverage(content, FILES))
        self.assertEqual(list(report.owners), sorted(FILES))


if __name__ == "__main__":
    unittest.main()
