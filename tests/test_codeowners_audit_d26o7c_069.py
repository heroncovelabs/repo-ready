import unittest

from repo_ready.codeowners_audit_d26o7c_069 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_owners,
    parse_codeowners,
)

FILES = [
    "README.md",
    "src/app.py",
    "src/lib/util.py",
    "docs/guide.md",
    "docs/api/index.md",
    "web/docs/page.md",
]


def owners(content: str, paths: list[str] = FILES) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.md @docs  # trailing\n")
        self.assertEqual([(rule.line, rule.pattern, rule.owners) for rule in rules],
                         [(3, "*.md", ("@docs",))])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        result = owners("* @default\n*.py @python\n/src/lib/ @lib\n")
        self.assertEqual(result["README.md"], ("@default",))
        self.assertEqual(result["src/app.py"], ("@python",))
        self.assertEqual(result["src/lib/util.py"], ("@lib",))

    def test_order_reversal_changes_winner(self) -> None:
        result = owners("/src/lib/ @lib\n*.py @python\n")
        self.assertEqual(result["src/lib/util.py"], ("@python",))

    def test_later_rule_without_owners_unowns_paths(self) -> None:
        result = owners("* @default\n/docs/\n")
        self.assertEqual(result["docs/guide.md"], ())
        self.assertEqual(result["README.md"], ("@default",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        result = owners("* @default\n*.md not-a-handle\n")
        self.assertEqual(result["README.md"], ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        result = owners("docs/ @docs\n")
        self.assertEqual(result["docs/guide.md"], ("@docs",))
        self.assertEqual(result["web/docs/page.md"], ("@docs",))

    def test_inner_slash_anchors_pattern_at_root(self) -> None:
        result = owners("docs/api @api\n")
        self.assertEqual(result["docs/api/index.md"], ("@api",))
        self.assertEqual(owners("api/index.md @api\n")["docs/api/index.md"], ())

    def test_anchored_directory_matches_only_at_root(self) -> None:
        result = owners("/docs/ @docs\n")
        self.assertEqual(result["docs/api/index.md"], ("@docs",))
        self.assertEqual(result["web/docs/page.md"], ())

    def test_single_star_matches_direct_children_only(self) -> None:
        result = owners("docs/* @docs\n")
        self.assertEqual(result["docs/guide.md"], ("@docs",))
        self.assertEqual(result["docs/api/index.md"], ())

    def test_double_star_spans_directories(self) -> None:
        result = owners("**/docs/** @docs\n")
        self.assertEqual(result["docs/api/index.md"], ("@docs",))
        self.assertEqual(result["web/docs/page.md"], ("@docs",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("*.py @python\n/docs/ @docs\n", FILES)
        self.assertEqual(report.unowned, ("README.md", "web/docs/page.md"))
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertFalse(report.ok)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        content = "*.py @old\n/vendor/ @vendor\n* @default\n"
        report = audit_ownership(content, FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3,)),
                DeadRule(2, "/vendor/", "no-match"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_ownership("* @default\n*.md @docs\n", FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_ownership("* @good bad@ @-nope @org/team\n", FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "bad@"), InvalidOwner(1, "*", "@-nope")),
        )
        self.assertEqual(report.coverage_percent, 0.0)

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @py dev@example.com\n"
        report = audit_ownership(content, list(reversed(FILES)) + ["README.md"])
        self.assertEqual(
            report.owner_counts,
            (("@a", 4), ("@b", 4), ("@py", 2), ("dev@example.com", 2)),
        )
        self.assertEqual([path for path, _ in report.assignments], sorted(FILES))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @default\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "no-match"),))


if __name__ == "__main__":
    unittest.main()
