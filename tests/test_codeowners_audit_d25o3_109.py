import unittest

from repo_ready.codeowners_audit_d25o3_109 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header comment\n\n*.py @py-team  # trailing comment\n\\#notes.txt @docs\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.txt", ("@docs",)),
            ),
        )
        self.assertTrue(rules[1].matches("#notes.txt"))

    def test_owner_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_matches_descendants_only(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/", "pkg/docs/a.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_globs(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file12.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @all\n/generated/\n")
        self.assertEqual(resolve_owners(rules, "generated/x.py"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@all",))


class TestAudit(unittest.TestCase):
    FILES = [
        "README.md",
        "src/app.py",
        "src/util.py",
        "src/legacy/old.py",
        "tools/run.sh",
        "src/app.py",
    ]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("/src/ @core\n*.md @docs\n", self.FILES)
        self.assertEqual(report.unowned, ("tools/run.sh",))
        self.assertEqual(report.total, 5)
        self.assertEqual(report.owned, 4)
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(report.owner_counts, (("@core", 3), ("@docs", 1)))
        self.assertEqual(list(report.owners_by_path), sorted(set(self.FILES)))

    def test_coverage_rounds_and_handles_empty(self) -> None:
        report = audit_codeowners("a.txt @a\n", ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_codeowners("* @a\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "\n".join(
            [
                "/src/legacy/ @legacy",
                "*.py @py",
                "/vendor/ @vendor",
                "* @all",
            ]
        )
        report = audit_codeowners(content, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "/src/legacy/", "shadowed", (4,)),
                DeadRule(2, "*.py", "shadowed", (4,)),
                DeadRule(3, "/vendor/", "no-match"),
            ),
        )
        self.assertEqual(report.unowned, ())

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("*.py @py\n/src/legacy/ @legacy\n", self.FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners("* @all bob\n*.py @py @bad_name\n", self.FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bob"), InvalidOwner(2, "@bad_name")),
        )
        self.assertEqual(report.unowned, tuple(sorted(set(self.FILES))))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_report_is_deterministic(self) -> None:
        content = "* @b @a\n/src/ @c\n"
        first = audit_codeowners(content, self.FILES)
        second = audit_codeowners(content, reversed(self.FILES))
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, (("@a", 2), ("@b", 2), ("@c", 3)))


if __name__ == "__main__":
    unittest.main()
