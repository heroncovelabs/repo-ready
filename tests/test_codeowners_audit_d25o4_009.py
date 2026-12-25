import unittest

from repo_ready.codeowners_audit_d25o4_009 import (
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n\\#notes @docs\ndocs/\n"
        )
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py-team",)), (4, "\\#notes", ("@docs",)), (5, "docs/", ())],
        )

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/app/main.js"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.py"))
        self.assertFalse(match_pattern("apps/", "apps"))
        self.assertFalse(match_pattern("apps/", "apps.py"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/a/b/intro.md"))
        self.assertTrue(match_pattern("/lib/**", "lib/x/y.c"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/main.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n* @all\n")
        self.assertEqual(resolve_owners(rules, "src/main.py"), ("@all",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_invalid_owner_rule_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "main.py"), ("@all",))


class TestAudit(unittest.TestCase):
    FILES = ["README.md", "src/app.py", "src/util.py", "docs/guide.md", "scripts/run.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("/src/ @backend\n*.md @docs @backend\n", self.FILES)
        self.assertEqual(report.unowned, ("scripts/run.sh",))
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(report.owners_by_path["docs/guide.md"], ("@docs", "@backend"))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "/src/ @backend\n*.md @docs @backend\n"
        report = audit_codeowners(content, self.FILES)
        self.assertEqual(list(report.owner_file_counts.items()), [("@backend", 4), ("@docs", 2)])
        shuffled = audit_codeowners(content, list(reversed(self.FILES)))
        self.assertEqual(report, shuffled)

    def test_dead_rules(self) -> None:
        content = "src/app.py @alice\n/src/ @backend\n/missing/ @ghost\n"
        report = audit_codeowners(content, self.FILES)
        dead = [(item.rule.line, item.reason, item.shadowed_by) for item in report.dead_rules]
        self.assertEqual(dead, [(1, "shadowed", (2,)), (3, "unmatched", ())])

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("/src/ @backend\nsrc/app.py @alice\n", self.FILES)
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners("* @all bob\n*.py @org/\n", self.FILES)
        self.assertEqual(report.invalid_owners, ((1, "bob"), (2, "@org/")))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_empty_file_list(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
