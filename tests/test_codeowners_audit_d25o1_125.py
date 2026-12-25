import unittest

from repo_ready.codeowners_audit_d25o1_125 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_rule,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team # trailing\n\\#notes @alice\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@alice",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/"), (OwnerRule(1, "vendor/", ()),))

    def test_owner_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "not-an-email@"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_patterns_match_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/ref.md"))
        self.assertFalse(match_pattern("docs/api", "pkg/docs/api/ref.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.js"))
        self.assertTrue(match_pattern("apps/", "lib/apps/x.js"))
        self.assertFalse(match_pattern("apps/", "apps"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("src/**", "src/a/b.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.js @js\n/web/ @web\n")
        self.assertEqual(effective_rule(rules, "web/app.js").owners, ("@web",))
        self.assertEqual(effective_rule(rules, "lib/app.js").owners, ("@js",))
        self.assertEqual(effective_rule(rules, "README").owners, ("@default",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/web/ @web\n*.js @js\n")
        self.assertEqual(effective_rule(rules, "web/app.js").owners, ("@js",))

    def test_no_match(self) -> None:
        self.assertIsNone(effective_rule(parse_codeowners("*.py @py"), "a.go"))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "*.py @py\n/vendor/\n",
            ["b.py", "a.py", "vendor/lib.py", "README.md", "a.py"],
        )
        self.assertEqual(
            report.owners,
            {"README.md": (), "a.py": ("@py",), "b.py": ("@py",), "vendor/lib.py": ()},
        )
        self.assertEqual(report.unowned, ("README.md", "vendor/lib.py"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules(self) -> None:
        content = "/docs/ @writers\n*.md @docs\n*.rs @rust\n"
        report = audit_coverage(content, ["docs/a.md", "docs/b.md", "src/main.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed", (2,)), DeadRule(rules[2], "unmatched")),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.md @docs\n", ["a.md", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle\n/secret/ nobody\n", ["x.py", "secret/k"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "bad-handle"), InvalidOwner(2, "/secret/", "nobody")),
        )
        self.assertEqual(report.owners["x.py"], ("@ok",))
        self.assertEqual(report.unowned, ("secret/k",))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @py @zed\n/docs/ @docs\n"
        files = ["docs/a.md", "a.py", "b.py", "c.txt", "docs/b.md"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, (("@zed", 3), ("@docs", 2), ("@py", 2)))
        self.assertEqual(audit_coverage(content, reversed(files)), report)
        self.assertEqual(report.coverage_percent, 100.0)

    def test_coverage_rounding_and_empty(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
