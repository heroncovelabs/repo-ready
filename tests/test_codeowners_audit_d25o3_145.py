import unittest

from repo_ready.codeowners_audit_d25o3_145 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # inline comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs", "dev@example.com")),
                CodeownersRule(5, "\\#notes", ("@me",)),
                CodeownersRule(6, "/empty", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "dev@localhost"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "app/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "app/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_matches_files_beneath_only(self) -> None:
        self.assertTrue(match_pattern("logs/", "logs/a.log"))
        self.assertTrue(match_pattern("logs/", "srv/logs/deep/a.log"))
        self.assertFalse(match_pattern("logs/", "logs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/guide/a.md"))
        self.assertTrue(match_pattern("**/tests/*.py", "pkg/sub/tests/test_x.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file12.txt"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@everyone",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @everyone\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# root ownership\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/legacy/ @old\n"
        "/src/ @core @lead\n"
        "*.rs @rust\n"
        "/scripts/ bad-handle\n"
    )
    FILES = [
        "README.md",
        "./src/app.py",
        "src/legacy/old.py",
        "src/app.py",
        "scripts/build.sh",
        "Makefile",
    ]

    def test_unowned_files_and_effective_owners(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners_by_path,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "scripts/build.sh": (),
                "src/app.py": ("@core", "@lead"),
                "src/legacy/old.py": ("@core", "@lead"),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "scripts/build.sh"))

    def test_dead_rules_are_shadowed_or_unmatched(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(3, "/src/", "shadowed", (5,)),
                DeadRule(4, "/src/legacy/", "shadowed", (5,)),
                DeadRule(6, "*.rs", "unmatched"),
            ),
        )

    def test_invalid_owner_handles_are_reported(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        again = audit_coverage(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(report, again)
        self.assertEqual(
            list(report.owner_file_counts.items()), [("@core", 2), ("@docs", 1), ("@lead", 2)]
        )
        self.assertEqual(report.total_files, 5)
        self.assertEqual(report.owned_files, 3)
        self.assertEqual(report.coverage_percent, 60.0)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        self.assertEqual(audit_coverage("a.txt @a\n", ["a.txt", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
