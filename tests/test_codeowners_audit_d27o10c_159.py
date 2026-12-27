import unittest

from repo_ready.codeowners_audit_d27o10c_159 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
            ),
        )

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPatternMatches(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "web/src/app.js"))
        self.assertTrue(pattern_matches("build/", "pkg/build/out.o"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.o"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.o"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertTrue(pattern_matches("src", "src/a/b.py"))
        self.assertTrue(pattern_matches("src", "src"))
        self.assertFalse(pattern_matches("src/", "src"))
        self.assertFalse(pattern_matches("src", "srcs/a.py"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/readme.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("docs/**", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))


class TestResolveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_invalid_owner_rule_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "x.py"), ("@all",))

    def test_rule_without_owners_unsets_ownership(self) -> None:
        rules = parse_codeowners("* @all\ngenerated/\n")
        self.assertEqual(resolve_owners(rules, "generated/a.py"), ())


class TestAuditCoverage(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "*.md @docs",  # line 1: shadowed by line 4 for every .md file
            "/src/ @core @alice",  # line 2
            "*.rs @rust",  # line 3: matches nothing
            "*.md @writers",  # line 4
            "scripts/ bogus",  # line 5: invalid owner
        ]
    )
    PATHS = ["src/main.py", "./README.md", "docs/guide.md", "scripts/run.sh", "src/main.py"]

    def test_unowned_paths_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.unowned, ("scripts/run.sh",))
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage_percent, 75.0)
        self.assertEqual(
            report.owners_by_path,
            {
                "README.md": ("@writers",),
                "docs/guide.md": ("@writers",),
                "scripts/run.sh": (),
                "src/main.py": ("@core", "@alice"),
            },
        )

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(1, "*.md", "shadowed"), DeadRule(3, "*.rs", "unmatched")),
        )

    def test_invalid_owners(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "scripts/", "bogus"),))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@alice", 1), ("@core", 1), ("@writers", 2)],
        )
        self.assertEqual(report, audit_coverage(self.CONTENT, reversed(self.PATHS)))

    def test_empty_inputs(self) -> None:
        report = audit_coverage("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["a.py"]).unowned, ("a.py",))


if __name__ == "__main__":
    unittest.main()
