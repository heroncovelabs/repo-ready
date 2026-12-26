import unittest

from repo_ready.codeowners_audit_d26o8b_172 import (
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
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (OwnerRule(1, "vendor/", ()),))


class TestPatternMatches(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "web/static/app.js"))
        self.assertTrue(pattern_matches("build/", "build/out.bin"))
        self.assertTrue(pattern_matches("build/", "pkg/build/out.bin"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.bin"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.bin"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_owns_descendants(self) -> None:
        self.assertTrue(pattern_matches("/apps/", "apps/web/src/main.ts"))
        self.assertFalse(pattern_matches("/apps/", "apps"))
        self.assertFalse(pattern_matches("/apps/", "applications/x.ts"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/readme.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**", "src/a/b.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestOwners(unittest.TestCase):
    def test_owner_handles(self) -> None:
        for owner in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@-bad", "@org/", "@a--b", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversed_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@all",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @core @org/reviewers\n"
        "/docs/ @docs\n"
        "*.md bad-handle\n"
        "/scripts/ @ops\n"
        "/src/gen/\n"
    )
    PATHS = [
        "src/app.py",
        "src/util.py",
        "src/gen/schema.py",
        "docs/index.md",
        "README.md",
        "setup.cfg",
        "src/app.py",
    ]

    def test_resolves_owners_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.owners_by_path,
            {
                "README.md": (),
                "docs/index.md": ("@docs",),
                "setup.cfg": (),
                "src/app.py": ("@core", "@org/reviewers"),
                "src/gen/schema.py": (),
                "src/util.py": ("@core", "@org/reviewers"),
            },
        )
        self.assertEqual(report.unowned, ("README.md", "setup.cfg", "src/gen/schema.py"))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (3, 7)),
                DeadRule(rules[4], "no-match"),
            ),
        )

    def test_invalid_owners(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "bad-handle"),))

    def test_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@core", 2), ("@docs", 1), ("@org/reviewers", 2)],
        )
        self.assertEqual(report.coverage_percent, 50.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = audit_coverage(self.CONTENT, self.PATHS)
        backward = audit_coverage(self.CONTENT, reversed(self.PATHS))
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward.owners_by_path), list(backward.owners_by_path))

    def test_coverage_rounding_and_empty(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
