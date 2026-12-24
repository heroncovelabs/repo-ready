import unittest

from repo_ready.codeowners_audit_d24a6_078 import (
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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("build/", "build/out.txt"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.txt"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.txt"))
        self.assertFalse(match_pattern("/build/", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_and_wildcards(self) -> None:
        self.assertTrue(match_pattern("/docs", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/a/b.md"))
        self.assertTrue(match_pattern("**/logs", "x/y/logs/a.log"))
        self.assertTrue(match_pattern("/src/**", "src/a/b/c.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("*", "any/path.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.md not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# ownership\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "/docs/ @org/docs\n"
        "*.rs @rust\n"
        "/scripts/ bad-handle\n"
        "/vendor/\n"
    )
    PATHS = [
        "src/app.py",
        "src/util.py",
        "docs/index.md",
        "README.md",
        "vendor/lib.c",
        "scripts/run.sh",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_unowned_files(self) -> None:
        self.assertEqual(
            self.report.unowned, ("README.md", "scripts/run.sh", "vendor/lib.c")
        )
        self.assertEqual(self.report.owners_by_path["src/app.py"], ("@core", "@py"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (3,)),
                DeadRule(rules[3], "no-match"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_counts_and_coverage_are_deterministic(self) -> None:
        self.assertEqual(
            self.report.owner_file_counts, {"@core": 2, "@org/docs": 1, "@py": 2}
        )
        self.assertEqual(list(self.report.owner_file_counts), ["@core", "@org/docs", "@py"])
        self.assertEqual(self.report.total, 6)
        self.assertEqual(self.report.coverage_percent, 50.0)
        shuffled = audit_coverage(self.CONTENT, reversed(self.PATHS))
        self.assertEqual(shuffled, self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "no-match")


if __name__ == "__main__":
    unittest.main()
