import unittest

from repo_ready.codeowners_audit_d24e1_139 import (
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n\\#notes @org/docs\ndocs/\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@org/docs",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("build/", "build/out.txt"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.txt"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.txt"))
        self.assertFalse(match_pattern("/build/", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_and_single_star_segment(self) -> None:
        self.assertTrue(match_pattern("/docs", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/a/b/test_c.py"))
        self.assertTrue(match_pattern("**/logs", "deep/nested/logs/x.log"))
        self.assertTrue(match_pattern("assets/**", "assets/img/logo.png"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @python\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@python",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @python\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@python",))

    def test_ownerless_rule_and_invalid_rule(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n/src/ not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(rules, "src/main.c"), ("@default",))


class AuditTests(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @core\n*.md @docs\n",
            ["src/a.py", "README.md", "setup.cfg", "scripts/run.sh", "src/a.py"],
        )
        self.assertEqual(report.unowned, ("scripts/run.sh", "setup.cfg"))
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.owners["src/a.py"], ("@core",))

    def test_dead_rules(self) -> None:
        report = audit_coverage(
            "*.py @early\n/missing/ @ghost\n* @catch-all\n/lib/ @lib\n",
            ["main.py", "lib/util.py"],
        )
        dead = {(d.rule.line, d.reason, d.shadowed_by) for d in report.dead_rules}
        self.assertEqual(dead, {(1, "shadowed", (3, 4)), (2, "no-match", ())})

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle\n/a/ @org/\n", ["a/x"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(1, "*", "bad-handle"),
                InvalidOwner(2, "/a/", "@org/"),
            ),
        )
        self.assertEqual(report.unowned, ("a/x",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @alpha @beta\n/docs/ @beta @beta\n"
        files = ["docs/a.md", "x.py", "y.py", "notes.txt"]
        first = audit_coverage(content, files)
        second = audit_coverage(content, list(reversed(files)))
        expected = (("@beta", 3), ("@alpha", 2), ("@zed", 1))
        self.assertEqual(first.owner_counts, expected)
        self.assertEqual(second.owner_counts, expected)
        self.assertEqual(first.coverage_percent, 100.0)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @team\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
