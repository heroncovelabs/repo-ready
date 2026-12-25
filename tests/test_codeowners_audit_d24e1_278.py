import unittest

from repo_ready.codeowners_audit_d24e1_278 import (
    DeadRule,
    InvalidHandle,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertFalse(OwnerRule(1, "build", ()).anchored)
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(OwnerRule(1, "/build", ()).anchored)
        self.assertTrue(OwnerRule(1, "src/build", ()).anchored)
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("src/build", "src/build/out.txt"))
        self.assertFalse(match_pattern("src/build", "lib/src/build/out.txt"))

    def test_directory_prefix_matches_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/", "site/docs/index.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("/docs/", "site/docs/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/api/readme.md"))
        self.assertTrue(match_pattern("docs/**", "docs/api/readme.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/today.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertFalse(match_pattern("*.py", "src/py"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @python\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @python\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@python",))

    def test_rule_without_owners_unowns_path(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_handle_is_skipped(self) -> None:
        content = "* @everyone\n*.py @python not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com", "@" + "a" * 39):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "dev@localhost", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# repository owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "/src/api/*.py @api\n"
        "*.rs @rust\n"
        "/scripts/ @ops bad_handle\n"
    )
    FILES = [
        "README.md",
        "src/main.py",
        "src/api/routes.py",
        "src/api/schema.json",
        "scripts/deploy.sh",
        "Makefile",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_resolves_owners_for_sorted_unique_files(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "src/api/routes.py": ("@api",),
                "src/api/schema.json": ("@api", "@core"),
                "src/main.py": ("@core",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "scripts/deploy.sh"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(6, "*.rs", "unmatched"),),
        )

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        report = audit_coverage("/src/ @core\n*.py @python\n/src/app.py @app\n", ["src/app.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "/src/", "shadowed", (3,)),
                DeadRule(2, "*.py", "shadowed", (3,)),
            ),
        )

    def test_invalid_handles(self) -> None:
        self.assertEqual(self.report.invalid_handles, (InvalidHandle(7, "bad_handle"),))

    def test_owner_file_counts_are_deterministic(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@api", 2), ("@core", 2), ("@docs", 1)],
        )

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.report.coverage_percent, 66.67)
        self.assertEqual(audit_coverage("* @all\n", ["a", "b/c"]).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
