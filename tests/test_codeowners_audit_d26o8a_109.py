import unittest

from repo_ready.codeowners_audit_d26o8a_109 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # inline comment\n\\#notes @scribe\ndocs/\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                Rule(3, "*.py", ("@py-team",)),
                Rule(4, "\\#notes", ("@scribe",)),
                Rule(5, "docs/", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("src/build", "src/build/out.txt"))
        self.assertFalse(pattern_matches("src/build", "lib/src/build/out.txt"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(pattern_matches("/docs/", "docs/a/b/c.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))
        self.assertFalse(pattern_matches("/docs/", "documentation/a.md"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/intro.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guides/intro.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("/src/**", "src/a/b.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_x.py"))
        self.assertFalse(pattern_matches("src/*.py", "src/a/b.py"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(pattern_matches("v?.txt", "v1.txt"))
        self.assertFalse(pattern_matches("v?.txt", "v10.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n* @default\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@default",))

    def test_empty_owner_rule_clears_ownership(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@default",))


class TestAuditCoverage(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "# Repository owners",
            "*.md @docs",
            "/src/ @core @platform-org/infra",
            "/src/legacy/ @legacy",
            "/src/legacy/ @archivists",
            "/terraform/ @ops",
            "*.go bogus-owner",
            "/vendor/",
        ]
    )
    FILES = [
        "README.md",
        "src/main.py",
        "src/util.py",
        "src/legacy/old.py",
        "vendor/lib.c",
        "Makefile",
        "./src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_per_path(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "src/legacy/old.py": ("@archivists",),
                "src/main.py": ("@core", "@platform-org/infra"),
                "src/util.py": ("@core", "@platform-org/infra"),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "vendor/lib.c"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(by_line[4], "shadowed", (5,)),
                DeadRule(by_line[6], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bogus-owner"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_file_counts,
            {"@archivists": 1, "@core": 2, "@docs": 1, "@platform-org/infra": 2},
        )
        self.assertEqual(list(self.report.owner_file_counts), sorted(self.report.owner_file_counts))
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @default\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(Rule(1, "*", ("@default",)), "unmatched"),))


if __name__ == "__main__":
    unittest.main()
