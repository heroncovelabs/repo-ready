import unittest

from repo_ready.codeowners_audit_d27o9a_157 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # inline comment\n\\#notes.md @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.md", ("@docs",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (OwnerRule(1, "vendor/", ()),))


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "web/static/app.js"))
        self.assertTrue(pattern_matches("docs/", "src/docs/guide.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/docs/", "docs/guide.md"))
        self.assertFalse(pattern_matches("/docs/", "src/docs/guide.md"))
        self.assertTrue(pattern_matches("src/api", "src/api/handlers/user.py"))
        self.assertFalse(pattern_matches("src/api", "lib/src/api/user.py"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/out/app.bin"))
        self.assertFalse(pattern_matches("build/", "build"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/index.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/api/index.md"))

    def test_double_star_and_question_mark(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(pattern_matches("v?.txt", "v1.txt"))
        self.assertFalse(pattern_matches("v?.txt", "v10.txt"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(pattern_matches("\\#notes.md", "#notes.md"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(effective_rule(rules, "README.md").owners, ("@everyone",))
        self.assertEqual(effective_rule(rules, "src/app.py").owners, ("@py",))
        self.assertEqual(effective_rule(rules, "src/legacy/old.py").owners, ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(effective_rule(rules, "src/legacy/old.py").owners, ("@py",))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(effective_rule(parse_codeowners("*.py @py\n"), "README.md"))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com", "@a-b"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("alice", "@-bad", "@bad-", "@a--b", "@org/", "@" + "x" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "*.md @docs",  # 1: shadowed by line 4 for every match
            "/src/ @core",  # 2
            "*.py @py",  # 3
            "* @fallback",  # 4
            "/src/ @core @lead",  # 5
            "/generated/",  # 6: explicitly unowned
            "/missing/ @nobody",  # 7: matches nothing
            "*.cfg bad-handle",  # 8
        ]
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/util/io.py",
        "generated/schema.json",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(parse_codeowners(self.CONTENT), self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ("@fallback",)),
                ("generated/schema.json", ()),
                ("src/app.py", ("@core", "@lead")),
                ("src/util/io.py", ("@core", "@lead")),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("generated/schema.json",))

    def test_unowned_when_nothing_matches(self) -> None:
        report = audit_coverage(parse_codeowners("/src/ @core\n"), ["src/a.py", "LICENSE"])
        self.assertEqual(report.unowned, ("LICENSE",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (5,)),
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[6], "unmatched"),
                DeadRule(rules[7], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(8, "bad-handle"),))

    def test_owner_counts_are_deterministic(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@core", 2), ("@lead", 2), ("@fallback", 1)),
        )
        again = audit_coverage(parse_codeowners(self.CONTENT), reversed(self.FILES))
        self.assertEqual(again, self.report)

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.report.total, 4)
        self.assertEqual(self.report.owned, 3)
        self.assertEqual(self.report.coverage_percent, 75.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(OwnerRule(1, "*", ("@all",)), "unmatched"),))


if __name__ == "__main__":
    unittest.main()
