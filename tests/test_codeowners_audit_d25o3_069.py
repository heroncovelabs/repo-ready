import unittest

from repo_ready.codeowners_audit_d25o3_069 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py  # trailing comment\n"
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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "app.js"))
        self.assertTrue(pattern_matches("*.js", "web/src/app.js"))
        self.assertTrue(pattern_matches("build/", "build/out.txt"))
        self.assertTrue(pattern_matches("build/", "pkg/build/out.txt"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.txt"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.txt"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(pattern_matches("/src", "src/a/b/c.py"))
        self.assertFalse(pattern_matches("/src", "srcs/c.py"))
        self.assertFalse(pattern_matches("src/", "src"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/intro.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("/lib/**", "lib/a/b.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))
        self.assertTrue(pattern_matches("*", "any/deep/file"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.py not-a-handle\n", "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global owners\n"
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "/src/ui/ @frontend\n"
        "/missing/ @ghost\n"
        "*.cfg bad-handle\n"
        "/src/ui/*.ts @frontend @core\n"
    )
    FILES = [
        "src/ui/app.ts",
        "README.md",
        "src/main.py",
        "setup.cfg",
        "src/ui/app.ts",
        "scripts/run.sh",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.FILES)

    def test_owners_by_path_is_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.audit.owners_by_path,
            {
                "README.md": ("@docs",),
                "scripts/run.sh": (),
                "setup.cfg": (),
                "src/main.py": ("@core", "@org/reviewers"),
                "src/ui/app.ts": ("@frontend", "@core"),
            },
        )
        self.assertEqual(list(self.audit.owners_by_path), sorted(self.audit.owners_by_path))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("scripts/run.sh", "setup.cfg"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (7,)),
                DeadRule(rules[3], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.audit.owner_counts,
            (("@core", 2), ("@docs", 1), ("@frontend", 1), ("@org/reviewers", 1)),
        )
        self.assertEqual(self.audit.coverage_percent, 60.0)

    def test_result_is_deterministic_across_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.FILES)), self.audit)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @default\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())
        self.assertEqual(
            audit.dead_rules, (DeadRule(OwnerRule(1, "*", ("@default",)), "unmatched"),)
        )

    def test_coverage_rounds_to_two_places(self) -> None:
        audit = audit_ownership("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
