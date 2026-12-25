import unittest

from repo_ready.codeowners_audit_d25o1_113 import (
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
    def test_comments_blank_lines_and_inline_comments(self) -> None:
        text = "# header\n\n*.py @py-team  # python files\n\\#notes @scribe\n"
        self.assertEqual(
            parse_codeowners(text),
            [
                OwnerRule(line=3, pattern="*.py", owners=("@py-team",)),
                OwnerRule(line=4, pattern="#notes", owners=("@scribe",)),
            ],
        )

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), [OwnerRule(1, "vendor/", ())])


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(pattern_matches("logs/", "logs/a/b.log"))
        self.assertTrue(pattern_matches("logs/", "app/logs/b.log"))
        self.assertFalse(pattern_matches("logs/", "logs"))

    def test_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/readme.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))
        self.assertTrue(pattern_matches("*", "any/path/here"))


class TestOwners(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@-bad", "@org/", "@a--b", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\nsrc/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversed_changes_winner(self) -> None:
        rules = parse_codeowners("src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @default\n*.py bogus\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_full_report(self) -> None:
        text = "\n".join(
            [
                "*.md @docs",
                "src/ @core @shared",
                "src/gen/ @bots",
                "src/ @core",
                "/missing/ @ghost",
                "scripts/ not_a_handle",
                "vendor/",
            ]
        )
        files = [
            "README.md",
            "src/app.py",
            "./src/gen/code.py",
            "vendor/lib.c",
            "tools/run.sh",
            "scripts/x.sh",
            "README.md",
        ]
        report = audit_coverage(parse_codeowners(text), files)

        self.assertEqual(list(report.owners_by_file), sorted(report.owners_by_file))
        self.assertEqual(report.owners_by_file["src/gen/code.py"], ("@core",))
        self.assertEqual(report.unowned, ("scripts/x.sh", "tools/run.sh", "vendor/lib.c"))
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(OwnerRule(2, "src/", ("@core", "@shared")), "shadowed"),
                DeadRule(OwnerRule(3, "src/gen/", ("@bots",)), "shadowed"),
                DeadRule(OwnerRule(5, "/missing/", ("@ghost",)), "unmatched"),
            ),
        )
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "not_a_handle"),))
        self.assertEqual(report.owner_file_counts, {"@core": 2, "@docs": 1})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        rules = parse_codeowners("* @b @a\n*.py @a\n")
        files = ["z.py", "a.txt", "m.py"]
        first = audit_coverage(rules, files)
        second = audit_coverage(rules, list(reversed(files)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owner_file_counts.items()), [("@a", 3), ("@b", 1)])
        self.assertEqual(first.coverage_percent, 100.0)

    def test_coverage_rounding_and_empty_list(self) -> None:
        rules = parse_codeowners("a.txt @x\n")
        self.assertEqual(audit_coverage(rules, ["a.txt", "b", "c"]).coverage_percent, 33.33)
        empty = audit_coverage(rules, [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(empty.dead_rules, (DeadRule(rules[0], "unmatched"),))


if __name__ == "__main__":
    unittest.main()
