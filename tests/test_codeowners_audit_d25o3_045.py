import unittest

from repo_ready.codeowners_audit_d25o3_045 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)

FILES = [
    "README.md",
    "docs/guide.md",
    "docs/api/index.md",
    "src/app.py",
    "src/web/app.js",
    "build/out.js",
    "tools/build/run.sh",
]


class TestParsing(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.md @docs # trailing\n\\#notes @a\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.md", ("@docs",)), (4, "\\#notes", ("@a",))],
        )


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n/src/ @core\n*.js @frontend\n")
        owners = effective_owners(rules, FILES)
        self.assertEqual(owners["src/app.py"], ("@core",))
        self.assertEqual(owners["src/web/app.js"], ("@frontend",))
        self.assertEqual(owners["README.md"], ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("*.js @frontend\n/src/ @core\n")
        self.assertEqual(effective_owners(rules, ["src/web/app.js"])["src/web/app.js"], ("@core",))

    def test_rule_without_owners_unowns_files(self) -> None:
        report = audit_coverage("* @all\n/docs/api/\n", FILES)
        self.assertEqual(report.unowned, ("docs/api/index.md",))


class TestPatterns(unittest.TestCase):
    def test_anchored_vs_unanchored_directory(self) -> None:
        anchored = effective_owners(parse_codeowners("/build/ @ci\n"), FILES)
        unanchored = effective_owners(parse_codeowners("build/ @ci\n"), FILES)
        self.assertEqual(anchored["build/out.js"], ("@ci",))
        self.assertEqual(anchored["tools/build/run.sh"], ())
        self.assertEqual(unanchored["tools/build/run.sh"], ("@ci",))

    def test_glob_wildcards(self) -> None:
        owners = effective_owners(parse_codeowners("docs/* @docs\n**/app.* @apps\n"), FILES)
        self.assertEqual(owners["docs/guide.md"], ("@docs",))
        self.assertEqual(owners["docs/api/index.md"], ())
        self.assertEqual(owners["src/app.py"], ("@apps",))
        self.assertEqual(owners["src/web/app.js"], ("@apps",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.md @docs\n/src/ @core @lead\n", FILES)
        self.assertEqual(report.unowned, ("build/out.js", "tools/build/run.sh"))
        self.assertEqual(report.total, 7)
        self.assertEqual(report.owned_count, 5)
        self.assertEqual(report.coverage_percent, 71.43)
        self.assertEqual(
            report.owner_file_counts, (("@docs", 3), ("@core", 2), ("@lead", 2))
        )

    def test_dead_rules(self) -> None:
        content = "*.js @old\n/missing/ @ghost\n/src/ @core\n/build/ @ci\n* @all\n"
        report = audit_coverage(content, FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.js", "shadowed", (5,)),
                DeadRule(2, "/missing/", "unmatched"),
                DeadRule(3, "/src/", "shadowed", (5,)),
                DeadRule(4, "/build/", "shadowed", (5,)),
            ),
        )

    def test_invalid_owner_rule_is_ignored(self) -> None:
        report = audit_coverage("* @all\n/src/ @core not-a-handle @-bad\n", FILES)
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(2, "/src/", "not-a-handle"),
                InvalidOwner(2, "/src/", "@-bad"),
            ),
        )
        self.assertEqual(report.owners["src/app.py"], ("@all",))
        self.assertEqual(report.dead_rules, ())

    def test_output_is_deterministic(self) -> None:
        content = "* @b @a\n"
        first = audit_coverage(content, reversed(FILES))
        second = audit_coverage(content, FILES + ["./README.md"])
        self.assertEqual(first, second)
        self.assertEqual(list(first.owners), sorted(FILES))
        self.assertEqual(first.owner_file_counts, (("@a", 7), ("@b", 7)))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
