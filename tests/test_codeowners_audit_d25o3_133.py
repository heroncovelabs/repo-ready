import unittest

from repo_ready.codeowners_audit_d25o3_133 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)

SAMPLE = """\
# Global fallback
*            @org/core

# Docs team owns docs, inline comment here
/docs/       @docs-team   # trailing comment
*.js         @frontend
/build/logs/ @ops
src/legacy/  @ops
src/         @backend
not-valid!   @bad_user!
"""


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual([rule.line for rule in rules], [2, 5, 6, 7, 8, 9, 10])
        self.assertEqual(rules[1].pattern, "/docs/")
        self.assertEqual(rules[1].owners, ("@docs-team",))

    def test_escaped_hash_is_literal(self) -> None:
        rules = parse_codeowners("\\#notes.md @alice\n")
        self.assertEqual(rules[0].pattern, "#notes.md")
        self.assertTrue(pattern_matches(rules[0].pattern, "#notes.md"))

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("vendor/\n")
        self.assertEqual(rules[0].owners, ())

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@alice"))
        self.assertTrue(is_valid_owner("@org/team-a"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("alice"))
        self.assertFalse(is_valid_owner("@bad_user!"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestMatching(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "web/static/app.js"))
        self.assertTrue(pattern_matches("logs/", "deep/logs/a.txt"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/logs/", "logs/a.txt"))
        self.assertFalse(pattern_matches("/logs/", "deep/logs/a.txt"))
        self.assertTrue(pattern_matches("src/api", "src/api/v1/x.py"))
        self.assertFalse(pattern_matches("src/api", "lib/src/api/x.py"))

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertTrue(pattern_matches("docs", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("docs/", "docs/index.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))
        self.assertFalse(pattern_matches("docs", "docsite/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("**/tests/*.py", "a/b/tests/t.py"))
        self.assertTrue(pattern_matches("**/tests/*.py", "tests/t.py"))
        self.assertTrue(pattern_matches("apps/**", "apps/x/y/z.txt"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(resolve_owners(rules, "README.md").owners, ("@org/core",))
        self.assertEqual(resolve_owners(rules, "docs/app.js").owners, ("@frontend",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py").owners, ("@backend",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("src/ @backend\nsrc/legacy/ @ops\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py").owners, ("@ops",))
        self.assertEqual(resolve_owners(rules, "src/new.py").owners, ("@backend",))

    def test_no_match_returns_none(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertIsNone(resolve_owners(rules, "src/main.py"))


class TestAudit(unittest.TestCase):
    def test_unowned_files(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n*.py @py\nvendor/\n")
        report = audit_coverage(
            rules, ["docs/a.md", "src/main.py", "Makefile", "vendor/lib.py"]
        )
        self.assertEqual(report.unowned, ("Makefile", "vendor/lib.py"))
        self.assertEqual(report.owned_files, 2)
        self.assertEqual(report.total_files, 4)
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        rules = parse_codeowners(SAMPLE)
        files = ["README.md", "docs/guide.md", "src/legacy/old.py", "src/app.js"]
        report = audit_coverage(rules, files)
        dead = {d.rule.line: d for d in report.dead_rules}
        self.assertEqual(dead[8], DeadRule(rules[4], "shadowed", (9,)))
        self.assertEqual(dead[7].reason, "unmatched")
        self.assertEqual(dead[10].reason, "unmatched")
        self.assertNotIn(2, dead)
        self.assertNotIn(5, dead)

    def test_invalid_owners_reported_and_excluded(self) -> None:
        rules = parse_codeowners("*.md @docs nobody\nsecret.txt @bad_user!\n")
        report = audit_coverage(rules, ["a.md", "secret.txt"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "nobody"), InvalidOwner(2, "@bad_user!")),
        )
        self.assertEqual(report.owners_by_file, {"a.md": ("@docs",)})
        self.assertEqual(report.unowned, ("secret.txt",))

    def test_owner_counts_are_deterministic(self) -> None:
        rules = parse_codeowners("* @zed\n*.py @alice @bob\n")
        files = ["b.py", "./a.py", "README", "a.py"]
        report = audit_coverage(rules, files)
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@alice", 2), ("@bob", 2), ("@zed", 1)],
        )
        self.assertEqual(list(report.owners_by_file), ["README", "a.py", "b.py"])
        self.assertEqual(report, audit_coverage(rules, reversed(files)))

    def test_coverage_percent_rounding_and_empty(self) -> None:
        rules = parse_codeowners("a @x\n")
        self.assertEqual(audit_coverage(rules, ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_coverage(rules, []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
