import unittest

from repo_ready.codeowners_audit_d26o7b_157 import (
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
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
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
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatch(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/", "pkg/docs/a.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_escaped_hash_and_normalized_paths(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))
        self.assertTrue(match_pattern("/src/", "./src/a.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @default\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_full_report(self) -> None:
        content = (
            "*.py @py\n"
            "/src/ @core @py\n"
            "/docs/ @docs\n"
            "/missing/ @ghost\n"
            "*.txt bogus\n"
            "/vendor/\n"
        )
        files = ["src/b.py", "src/a.py", "docs/x.md", "README.md", "vendor/lib.c", "src/a.py"]
        report = audit_coverage(content, files)

        self.assertEqual(
            list(report.owners_by_path),
            ["README.md", "docs/x.md", "src/a.py", "src/b.py", "vendor/lib.c"],
        )
        self.assertEqual(report.owners_by_path["src/a.py"], ("@core", "@py"))
        self.assertEqual(report.unowned, ("README.md", "vendor/lib.c"))
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (2,)),
                DeadRule(4, "/missing/", "unmatched"),
            ),
        )
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "*.txt", "bogus"),))
        self.assertEqual(report.owner_counts, {"@core": 2, "@docs": 1, "@py": 2})
        self.assertEqual(list(report.owner_counts), ["@core", "@docs", "@py"])
        self.assertEqual(report.coverage_percent, 60.0)

    def test_unowned_files_without_catch_all(self) -> None:
        report = audit_coverage("/src/ @core\n", ["src/a.py", "setup.py", "Makefile"])
        self.assertEqual(report.unowned, ("Makefile", "setup.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @core\n", ["src/a.py", "README.md"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        content = "* @all\n/src/ @core\n"
        files = ["src/b.py", "a.md", "src/a.py"]
        self.assertEqual(audit_coverage(content, files), audit_coverage(content, files[::-1]))

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
