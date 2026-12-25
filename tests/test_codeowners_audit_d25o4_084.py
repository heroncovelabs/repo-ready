import unittest

from repo_ready.codeowners_audit_d25o4_084 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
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
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("build/", "build/out.txt"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.txt"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_anchored_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.txt"))
        self.assertFalse(match_pattern("/build/", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "src/docs/api/index.md"))

    def test_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("*", "any/deep/file"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_empty_owners_clear_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @default\n*.py not-a-handle\n", "a.py"), ("@default",))


class TestAuditCoverage(unittest.TestCase):
    def test_full_report(self) -> None:
        content = (
            "*.md @docs\n"
            "/src/ @core\n"
            "*.py @py @core\n"
            "/tools/ bogus\n"
            "/missing/ @ghost\n"
            "/vendor/\n"
        )
        files = ["README.md", "src/app.py", "src/util.py", "tools/run.sh", "vendor/x.c", "src/app.py"]
        report = audit_coverage(content, files)

        self.assertEqual(report.unowned, ("tools/run.sh", "vendor/x.c"))
        self.assertEqual(report.owners["src/app.py"], ("@py", "@core"))
        self.assertEqual(report.owner_counts, {"@core": 2, "@py": 2, "@docs": 1})
        self.assertEqual(list(report.owner_counts), ["@core", "@py", "@docs"])
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report.invalid_owners, (InvalidOwner(4, "/tools/", "bogus"),))
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(2, "/src/", "shadowed", (3,)),
                DeadRule(5, "/missing/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("/src/ @core\n*.py @py\n", ["src/a.py", "src/b.txt"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_unowned_files_without_rules(self) -> None:
        report = audit_coverage("# nothing yet\n", ["b.txt", "a.txt", "c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b.txt", "c.txt"))
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.coverage_percent, 0.0)

    def test_coverage_rounding_and_empty_list(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        files = ["z.py", "a.txt", "m.py", "b/c.txt"]
        self.assertEqual(audit_coverage(content, files), audit_coverage(content, reversed(files)))


if __name__ == "__main__":
    unittest.main()
