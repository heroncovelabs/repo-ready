import unittest

from repo_ready.codeowners_audit_d25o2_072 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_rule,
    is_valid_owner,
    parse_rules,
    pattern_matches,
)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@a-b", "@org/team_x", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPatternMatches(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "src/deep/app.js"))
        self.assertTrue(pattern_matches("build/", "src/build/out.txt"))
        self.assertTrue(pattern_matches("README", "docs/README"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.txt"))
        self.assertFalse(pattern_matches("/build/", "src/build/out.txt"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "src/docs/api/index.md"))
        self.assertTrue(pattern_matches("/README", "README"))
        self.assertFalse(pattern_matches("/README", "docs/README"))

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertTrue(pattern_matches("/src", "src/a/b.py"))
        self.assertTrue(pattern_matches("src/", "src/a/b.py"))
        self.assertFalse(pattern_matches("src/", "src"))
        self.assertTrue(pattern_matches("src", "src"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))
        self.assertTrue(pattern_matches("*", "any/where/file"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_rules("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(effective_rule(rules, "README.md").owners, ("@all",))
        self.assertEqual(effective_rule(rules, "src/app.py").owners, ("@py",))
        self.assertEqual(effective_rule(rules, "src/legacy/old.py").owners, ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_rules("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(effective_rule(rules, "src/legacy/old.py").owners, ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_rules("* @all\n*.py @py not-a-handle\n")
        self.assertEqual(effective_rule(rules, "a.py").owners, ("@all",))

    def test_no_match(self) -> None:
        self.assertIsNone(effective_rule(parse_rules("/docs/ @d\n"), "src/a.py"))


class TestAuditCoverage(unittest.TestCase):
    FILES = ["README.md", "src/app.py", "src/util.py", "docs/guide.md", "scripts/run.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n/docs/ @docs\n", self.FILES)
        self.assertEqual(report.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report.owners["src/app.py"], ("@py",))

    def test_ownerless_rule_makes_files_unowned(self) -> None:
        report = audit_coverage("* @all\n/scripts/\n", self.FILES)
        self.assertEqual(report.unowned, ("scripts/run.sh",))
        self.assertEqual(report.coverage_percent, 80.0)

    def test_dead_rules(self) -> None:
        report = audit_coverage("*.py @py\n/vendor/ @v\n* @all\n", self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(OwnerRule(1, "*.py", ("@py",)), "shadowed", (3,)),
                DeadRule(OwnerRule(2, "/vendor/", ("@v",)), "no-match"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", self.FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @all bob\n*.md @ok @bad--name\n", self.FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bob"), InvalidOwner(2, "@bad--name")),
        )
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @all\n*.py @py @all\n/docs/ @docs\n"
        report = audit_coverage(content, self.FILES)
        again = audit_coverage(content, list(reversed(self.FILES)))
        self.assertEqual(report.owner_counts, (("@all", 4), ("@py", 2), ("@docs", 1)))
        self.assertEqual(report.owner_counts, again.owner_counts)
        self.assertEqual(list(report.owners), sorted(self.FILES))

    def test_coverage_rounding_and_empty(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
