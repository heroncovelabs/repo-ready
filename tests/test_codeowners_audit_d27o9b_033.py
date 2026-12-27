import unittest

from repo_ready.codeowners_audit_d27o9b_033 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @scribe\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@scribe",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "docs/#notes"))

    def test_owner_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.py"))
        self.assertTrue(match_pattern("apps/", "src/apps/x.py"))
        self.assertFalse(match_pattern("apps/", "apps"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/guide.md"))
        self.assertFalse(match_pattern("docs/*", "docs/deep/guide.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(match_pattern("vendor/**", "vendor/a/b.c"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@everyone",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @everyone\n/generated/\n")
        self.assertEqual(resolve_owners(rules, "generated/a.py"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py @lead\n"
        "/src/ @src\n"
        "/src/*.py @lead\n"
        "*.rb @ruby\n"
        "docs/ bad-handle\n"
    )
    FILES = ["src/app.py", "src/pkg/mod.py", "tools/run.py", "README.md", "docs/a.md"]

    def test_assignments_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.assignments,
            {
                "README.md": (),
                "docs/a.md": (),
                "src/app.py": ("@lead",),
                "src/pkg/mod.py": ("@src",),
                "tools/run.py": ("@py", "@lead"),
            },
        )
        self.assertEqual(report.unowned, ("README.md", "docs/a.md"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[3], "unmatched"),),
        )

    def test_fully_shadowed_rule_is_dead(self) -> None:
        content = "/src/*.py @old\n*.py @new\n"
        report = audit_coverage(content, ["src/a.py", "src/b.py"])
        rules = parse_codeowners(content)
        self.assertEqual(report.dead_rules, (DeadRule(rules[0], "shadowed", (2,)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "*.py @old\n/src/ @new\n"
        report = audit_coverage(content, ["src/a.py", "tools/b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad @also/\n", ["a.txt"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad"), InvalidOwner(1, "@also/")),
        )

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(report.owner_counts, (("@lead", 2), ("@py", 1), ("@src", 1)))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report, audit_coverage(self.CONTENT, self.FILES))

    def test_coverage_rounding_and_duplicates(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())


if __name__ == "__main__":
    unittest.main()
