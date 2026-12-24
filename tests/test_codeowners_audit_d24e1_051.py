import unittest

from repo_ready.codeowners_audit_d24e1_051 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n"
            "\n"
            "*.py @py-team  # trailing comment\n"
            "\\#notes.txt @writer\n"
            "/build/\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.txt", ("@writer",)),
                OwnerRule(5, "/build/", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@acme/web-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class MatchTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "docs", ("@a",))
        self.assertTrue(rule.matches("docs/readme.md"))
        self.assertTrue(rule.matches("pkg/docs/guide.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        rule = OwnerRule(1, "/docs", ("@a",))
        self.assertTrue(rule.matches("docs/readme.md"))
        self.assertFalse(rule.matches("pkg/docs/guide.md"))
        self.assertTrue(OwnerRule(1, "src/app", ("@a",)).matches("src/app/main.py"))
        self.assertFalse(OwnerRule(1, "src/app", ("@a",)).matches("lib/src/app/main.py"))

    def test_directory_prefix_requires_directory(self) -> None:
        rule = OwnerRule(1, "build/", ("@a",))
        self.assertTrue(rule.matches("build/out/app.bin"))
        self.assertTrue(rule.matches("sub/build/app.bin"))
        self.assertFalse(rule.matches("build"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(OwnerRule(1, "*.js", ("@a",)).matches("web/app.js"))
        self.assertFalse(OwnerRule(1, "*.js", ("@a",)).matches("web/app.jsx"))
        self.assertTrue(OwnerRule(1, "docs/*", ("@a",)).matches("docs/a.md"))
        self.assertFalse(OwnerRule(1, "docs/*", ("@a",)).matches("docs/sub/a.md"))
        self.assertTrue(OwnerRule(1, "docs/**", ("@a",)).matches("docs/sub/a.md"))
        self.assertTrue(OwnerRule(1, "**/logs", ("@a",)).matches("a/b/logs/x.log"))
        self.assertTrue(OwnerRule(1, "file?.txt", ("@a",)).matches("file1.txt"))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @python\n/src/legacy/ @legacy\n")
        self.assertEqual(effective_owners(rules, "README.md"), ("@default",))
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@python",))
        self.assertEqual(effective_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @python\n")
        self.assertEqual(effective_owners(rules, "src/legacy/old.py"), ("@python",))

    def test_empty_owner_rule_unassigns(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @default\n*.py not-a-handle\n")
        self.assertEqual(effective_owners(rules, "app.py"), ("@default",))


class AuditTests(unittest.TestCase):
    CONTENT = (
        "*.md @docs\n"            # line 1: shadowed by line 4 for every .md file
        "/src/ @core @lead\n"     # line 2
        "/missing/ @ghost\n"      # line 3: matches nothing
        "*.md @writers\n"         # line 4
        "/scripts/ bad handle\n"  # line 5: invalid owners
    )
    PATHS = [
        "README.md",
        "src/main.py",
        "src/util.py",
        "src/guide.md",
        "scripts/run.sh",
        "Makefile",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "Makefile": (),
                "README.md": ("@writers",),
                "scripts/run.sh": (),
                "src/guide.md": ("@writers",),
                "src/main.py": ("@core", "@lead"),
                "src/util.py": ("@core", "@lead"),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(
            self.report.invalid_owners,
            (InvalidOwner(5, "bad"), InvalidOwner(5, "handle")),
        )

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@core", 2), ("@lead", 2), ("@writers", 2)),
        )
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_audit_is_deterministic_across_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.PATHS)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @default\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "unmatched")


if __name__ == "__main__":
    unittest.main()
