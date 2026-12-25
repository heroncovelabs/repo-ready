import unittest

from repo_ready.codeowners_audit_d25o2_184 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n  \n\\#notes @docs\n")
        self.assertEqual(
            rules,
            (OwnerRule(3, "*.py", ("@py",)), OwnerRule(5, "\\#notes", ("@docs",))),
        )

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (OwnerRule(1, "vendor/", ()),))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build"))
        self.assertTrue(match_pattern("build", "src/build/out.o"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.py"))
        self.assertTrue(match_pattern("apps/", "nested/apps/main.py"))
        self.assertFalse(match_pattern("apps/", "apps"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("**/logs", "x/y/logs/today.txt"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("*", "any/path.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(text, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        text = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@py",))

    def test_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @everyone\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @everyone\n*.py @bad!name\n", "a.py"), ("@everyone",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@org/team-a", "@a-b", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@a--b", "@" + "x" * 40, "@org/", "a@b"):
            self.assertFalse(is_valid_owner(token), token)


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n/docs/ @docs\n", ["src/a.py", "docs/x.md", "Makefile"])
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(report.owners_by_file["src/a.py"], ("@py",))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_dead_rules(self) -> None:
        text = "*.py @py\n/missing/ @ghost\n* @everyone\n/src/ @src\n"
        report = audit_coverage(text, ["src/a.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (4,)),
                DeadRule(2, "/missing/", "no-match"),
            ),
        )

    def test_invalid_owners_reported(self) -> None:
        report = audit_coverage("* @ok bad-handle @also/ok\n", ["a.txt"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(1, "bad-handle"),))
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        text = "* @zed @alpha\n*.py @alpha @py\n"
        files = ["b.py", "a.py", "./README.md", "a.py"]
        report = audit_coverage(text, files)
        self.assertEqual(list(report.owners_by_file), ["README.md", "a.py", "b.py"])
        self.assertEqual(
            list(report.owner_file_counts.items()), [("@alpha", 3), ("@py", 2), ("@zed", 1)]
        )
        self.assertEqual(report, audit_coverage(text, reversed(files)))
        self.assertEqual(report.coverage_percent, 100.0)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "no-match"),))


if __name__ == "__main__":
    unittest.main()
