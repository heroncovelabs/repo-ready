import unittest

from repo_ready.codeowners_audit_d26o7c_172 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py-team  # inline comment\n\\#notes.md @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [
                OwnerRule(line=3, pattern="*.py", owners=("@py-team",)),
                OwnerRule(line=4, pattern="#notes.md", owners=("@docs",)),
            ],
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("/vendor/")[0].owners, ())


class TestMatching(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        return OwnerRule(1, pattern, ("@o",)).matches(path)

    def test_unanchored_pattern_matches_any_depth(self) -> None:
        self.assertTrue(self.match("build", "build/out.txt"))
        self.assertTrue(self.match("build", "src/build/out.txt"))
        self.assertTrue(self.match("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(self.match("/build", "build/out.txt"))
        self.assertFalse(self.match("/build", "src/build/out.txt"))
        self.assertTrue(self.match("docs/api", "docs/api/index.md"))
        self.assertFalse(self.match("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_matches_contents_only(self) -> None:
        self.assertTrue(self.match("logs/", "app/logs/today.log"))
        self.assertFalse(self.match("logs/", "logs"))

    def test_single_star_segment_matches_direct_children(self) -> None:
        self.assertTrue(self.match("docs/*", "docs/readme.md"))
        self.assertFalse(self.match("docs/*", "docs/guide/intro.md"))

    def test_wildcards(self) -> None:
        self.assertTrue(self.match("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(self.match("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(self.match("file?.txt", "file1.txt"))
        self.assertFalse(self.match("file?.txt", "file10.txt"))
        self.assertFalse(self.match("src/*.py", "src/pkg/mod.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py-team\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py-team",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py-team\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py-team",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        rules = parse_codeowners("* @everyone\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py-team not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@everyone",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "/src/api/*.py @api\n"
        "/missing/ @ghost\n"
        "*.cfg bad@ @ops\n"
    )
    FILES = [
        "src/api/routes.py",
        "./src/main.py",
        "README.md",
        "scripts/deploy.sh",
        "setup.cfg",
    ]

    def setUp(self) -> None:
        self.rules = parse_codeowners(self.TEXT)
        self.report = audit_ownership(self.rules, self.FILES)

    def test_owners_by_file(self) -> None:
        self.assertEqual(
            self.report.owners_by_file,
            {
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "setup.cfg": (),
                "src/api/routes.py": ("@api",),
                "src/main.py": ("@core",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/deploy.sh", "setup.cfg"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(self.rules[2], "shadowed"), DeadRule(self.rules[4], "no-match")),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad@"),))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@api": 1, "@core": 1, "@docs": 1})
        self.assertEqual(list(self.report.owner_file_counts), ["@api", "@core", "@docs"])
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.rules, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership(self.rules, []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
