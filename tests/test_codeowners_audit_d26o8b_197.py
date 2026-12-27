import unittest

from repo_ready.codeowners_audit_d26o8b_197 import (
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
        rules = parse_codeowners(
            "# header comment\n\n*.py @py-team  # trailing comment\n   \n/docs/ @org/docs\n"
        )
        self.assertEqual(
            rules,
            [
                OwnerRule(line=3, pattern="*.py", owners=("@py-team",)),
                OwnerRule(line=5, pattern="/docs/", owners=("@org/docs",)),
            ],
        )

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), [OwnerRule(1, "vendor/", ())])

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("Makefile", "Makefile"))
        self.assertTrue(match_pattern("Makefile", "tools/build/Makefile"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertFalse(match_pattern("*.js", "web/src/app.jsx"))

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        self.assertTrue(match_pattern("/Makefile", "Makefile"))
        self.assertFalse(match_pattern("/Makefile", "tools/Makefile"))
        self.assertTrue(match_pattern("src/core", "src/core/engine.py"))
        self.assertFalse(match_pattern("src/core", "lib/src/core/engine.py"))

    def test_directory_prefixes(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/index.ts"))
        self.assertTrue(match_pattern("apps/", "services/apps/main.go"))
        self.assertFalse(match_pattern("apps/", "apps"))
        self.assertTrue(match_pattern("/build/logs/", "build/logs/out.txt"))
        self.assertFalse(match_pattern("/build/logs/", "src/build/logs/out.txt"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/setup.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/pkg/sub/test_b.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("*", "deep/nested/file"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(text, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        text = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(text, "src/legacy/old.py"), ("@py",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        text = "* @everyone\n/generated/\n"
        self.assertEqual(owners_of(text, "generated/api.py"), ())

    def test_invalid_owners_are_not_effective(self) -> None:
        self.assertEqual(owners_of("* @good not-valid\n", "x.py"), ("@good",))


class TestAuditCoverage(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_codeowners(
            "*.md @docs\n"
            "/src/ @core bogus\n"
            "*.md @writers\n"
            "/ghost/ @nobody\n"
            "/src/vendor/\n"
        )
        self.files = [
            "./src/main.py",
            "src/util.py",
            "README.md",
            "src/vendor/lib.c",
            "scripts/run.sh",
            "src/main.py",
        ]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(self.rules, self.files)
        self.assertEqual(report.unowned, ("scripts/run.sh", "src/vendor/lib.c"))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(
            list(report.owners_by_file),
            ["README.md", "scripts/run.sh", "src/main.py", "src/util.py", "src/vendor/lib.c"],
        )

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        report = audit_coverage(self.rules, self.files)
        self.assertEqual(list(report.owner_file_counts.items()), [("@core", 2), ("@writers", 1)])
        self.assertEqual(report, audit_coverage(self.rules, reversed(self.files)))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.rules, self.files)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(self.rules[0], "shadowed", (3,)),
                DeadRule(self.rules[3], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.rules, self.files)
        self.assertEqual(report.invalid_owners, (InvalidOwner(line=2, owner="bogus"),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage([], ["a.py", "b.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_file_counts, {})

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage(self.rules, [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(len(report.dead_rules), len(self.rules))


if __name__ == "__main__":
    unittest.main()
