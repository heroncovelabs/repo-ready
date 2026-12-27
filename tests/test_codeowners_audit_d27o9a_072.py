import unittest

from repo_ready.codeowners_audit_d27o9a_072 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n\\#notes.md @docs\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.md", ("@docs",)),
            ),
        )
        self.assertTrue(rules[1].matches("#notes.md"))

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/core-team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def test_anchored_vs_unanchored(self) -> None:
        anchored = OwnerRule(1, "/build", ("@a",))
        unanchored = OwnerRule(2, "build", ("@a",))
        self.assertTrue(anchored.anchored)
        self.assertFalse(unanchored.anchored)
        self.assertTrue(anchored.matches("build/out.o"))
        self.assertFalse(anchored.matches("src/build/out.o"))
        self.assertTrue(unanchored.matches("src/build/out.o"))

    def test_inner_slash_anchors_pattern(self) -> None:
        rule = OwnerRule(1, "docs/api", ("@a",))
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("src/docs/api/index.md"))

    def test_directory_prefix_only_matches_directories(self) -> None:
        rule = OwnerRule(1, "logs/", ("@a",))
        self.assertTrue(rule.matches("app/logs/today.txt"))
        self.assertFalse(rule.matches("app/logs"))

    def test_globs(self) -> None:
        star = OwnerRule(1, "docs/*", ("@a",))
        self.assertTrue(star.matches("docs/guide.md"))
        self.assertFalse(star.matches("docs/deep/guide.md"))
        self.assertTrue(OwnerRule(1, "*.js", ("@a",)).matches("web/app.js"))
        self.assertTrue(OwnerRule(1, "src/**/test_?.py", ("@a",)).matches("src/a/b/test_x.py"))
        self.assertFalse(OwnerRule(1, "src/*.py", ("@a",)).matches("src/pkg/mod.py"))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_later_ownerless_rule_unowns(self) -> None:
        rules = parse_codeowners("* @everyone\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py not_a_handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@everyone",))


class AuditTests(unittest.TestCase):
    CODEOWNERS = "\n".join(
        [
            "# ownership",
            "*.md @docs",
            "/src/ @core @org/reviewers",
            "/src/api/ @api",
            "src/api/*.py @api-py",
            "*.rs @rust",
            "/tools/ bogus",
        ]
    )
    FILES = [
        "src/api/routes.py",
        "README.md",
        "src/main.py",
        "scripts/run.sh",
        "src/main.py",
        "docs/guide.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CODEOWNERS, self.FILES)

    def test_owners_by_path_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            (
                ("README.md", ("@docs",)),
                ("docs/guide.md", ("@docs",)),
                ("scripts/run.sh", ()),
                ("src/api/routes.py", ("@api-py",)),
                ("src/main.py", ("@core", "@org/reviewers")),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/run.sh",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CODEOWNERS)
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(rules[2], (5,)), DeadRule(rules[4], ())),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@api-py", 1), ("@core", 1), ("@docs", 2), ("@org/reviewers", 1)),
        )
        self.assertEqual(self.report.total, 5)
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CODEOWNERS, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(OwnerRule(1, "*", ("@a",)), ()),))


if __name__ == "__main__":
    unittest.main()
