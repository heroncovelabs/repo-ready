import unittest

from repo_ready.codeowners_audit_d25o3_121 import (
    DeadRule,
    InvalidHandle,
    OwnerRule,
    audit_ownership,
    effective_rule,
    is_valid_handle,
    parse_rules,
    pattern_matches,
)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @alice\n"
        self.assertEqual(
            parse_rules(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@alice",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_rules("/vendor/\n"), (OwnerRule(1, "/vendor/", ()),))


class TestPatternMatches(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "web/static/app.js"))
        self.assertTrue(pattern_matches("build/", "build/out.bin"))
        self.assertTrue(pattern_matches("build/", "pkg/build/out.bin"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.bin"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.bin"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(pattern_matches("/src/", "src/a/b/c.py"))
        self.assertTrue(pattern_matches("/src", "src/a/b/c.py"))
        self.assertFalse(pattern_matches("/src/", "src"))
        self.assertFalse(pattern_matches("/src/", "srcfile.py"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/guide.md"))
        self.assertTrue(pattern_matches("docs/**", "docs/sub/guide.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("file?.txt", "dir/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "dir/file12.txt"))
        self.assertTrue(pattern_matches("*", "any/deep/path.txt"))


class TestEffectiveRule(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_rules("* @everyone\n*.py @py-team\n/src/legacy/ @old-guard\n")
        self.assertEqual(effective_rule(rules, "README.md").owners, ("@everyone",))
        self.assertEqual(effective_rule(rules, "src/app.py").owners, ("@py-team",))
        self.assertEqual(effective_rule(rules, "src/legacy/app.py").owners, ("@old-guard",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_rules("/src/legacy/ @old-guard\n*.py @py-team\n")
        self.assertEqual(effective_rule(rules, "src/legacy/app.py").owners, ("@py-team",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_rules("* @everyone\n*.py not-a-handle\n")
        self.assertEqual(effective_rule(rules, "app.py").owners, ("@everyone",))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(effective_rule(parse_rules("*.go @gophers\n"), "app.py"))


class TestHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_handle(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_handle(handle), handle)


class TestAuditOwnership(unittest.TestCase):
    CONTENT = (
        "# CODEOWNERS\n"
        "*.md @docs\n"
        "/src/ @core @alice\n"
        "/src/gen/\n"
        "*.rs @rustaceans\n"
        "/src/ @core\n"
        "/tools/ bad-handle\n"
    )
    PATHS = [
        "src/main.py",
        "src/gen/schema.py",
        "README.md",
        "docs/guide.md",
        "tools/run.sh",
        "setup.cfg",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_ownership(self.CONTENT, self.PATHS)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": ("@docs",),
                "docs/guide.md": ("@docs",),
                "setup.cfg": (),
                "src/gen/schema.py": ("@core",),
                "src/main.py": ("@core",),
                "tools/run.sh": (),
            },
        )
        self.assertEqual(list(self.report.owners), sorted(self.report.owners))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("setup.cfg", "tools/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_rules(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[1], (6,)),
                DeadRule(rules[2], (6,)),
                DeadRule(rules[3], ()),
            ),
        )

    def test_invalid_handles(self) -> None:
        self.assertEqual(self.report.invalid_handles, (InvalidHandle(7, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@core": 2, "@docs": 2})
        self.assertEqual(list(self.report.owner_file_counts), ["@core", "@docs"])
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.PATHS)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})
        self.assertEqual(report.unowned, ())


if __name__ == "__main__":
    unittest.main()
