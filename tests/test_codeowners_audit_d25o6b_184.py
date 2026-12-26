import unittest

from repo_ready.codeowners_audit_d25o6b_184 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class ParseCodeownersTestCase(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# top comment\n"
            "\n"
            "*.py @py-team  # trailing comment\n"
            "\\#notes.md @docs\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.md", ("@docs",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        rules = parse_codeowners("\\#notes.md @docs\n")
        self.assertEqual(resolve_owners(rules, "#notes.md"), ("@docs",))


class MatchingTestCase(unittest.TestCase):
    def owners(self, content: str, path: str) -> tuple[str, ...]:
        return resolve_owners(parse_codeowners(content), path)

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @ops\n"
        self.assertEqual(self.owners(content, "build/out.txt"), ("@ops",))
        self.assertEqual(self.owners(content, "app/build/out.txt"), ("@ops",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @ops\n"
        self.assertEqual(self.owners(content, "build/out.txt"), ("@ops",))
        self.assertEqual(self.owners(content, "app/build/out.txt"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "src/app @dev\n"
        self.assertEqual(self.owners(content, "src/app/main.py"), ("@dev",))
        self.assertEqual(self.owners(content, "lib/src/app/main.py"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(self.owners(content, "logs/today.txt"), ("@ops",))
        self.assertEqual(self.owners(content, "logs"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(self.owners(content, "docs/index.md"), ("@docs",))
        self.assertEqual(self.owners(content, "docs/api/ref.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(self.owners("docs/** @docs\n", "docs/api/ref.md"), ("@docs",))
        self.assertEqual(self.owners("**/tests @qa\n", "a/b/tests/t.py"), ("@qa",))

    def test_extension_glob_and_question_mark(self) -> None:
        self.assertEqual(self.owners("*.js @web\n", "a/b/c.js"), ("@web",))
        self.assertEqual(self.owners("v?.txt @rel\n", "v1.txt"), ("@rel",))
        self.assertEqual(self.owners("v?.txt @rel\n", "v10.txt"), ())


class PrecedenceTestCase(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @everyone\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@everyone",))


class OwnerValidationTestCase(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@user", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("user", "@-user", "@user-", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class AuditCoverageTestCase(unittest.TestCase):
    CONTENT = (
        "# Owners\n"
        "*.md @docs\n"
        "/src/ @dev\n"
        "/src/core/ @core @dev\n"
        "/src/core/*.py @core\n"
        "/missing/ @ghost\n"
        "*.cfg bad_handle\n"
        "/vendor/\n"
    )
    FILES = [
        "src/core/engine.py",
        "src/app.py",
        "README.md",
        "vendor/lib.c",
        "setup.cfg",
        "./src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": ("@docs",),
                "setup.cfg": (),
                "src/app.py": ("@dev",),
                "src/core/engine.py": ("@core",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("setup.cfg", "vendor/lib.c"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(4, "/src/core/", "shadowed", (5,)),
                DeadRule(6, "/missing/", "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(
            self.report.invalid_owners,
            (InvalidOwner(7, "*.cfg", "bad_handle"),),
        )

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@core": 1, "@dev": 1, "@docs": 1})
        self.assertEqual(list(self.report.owner_counts), ["@core", "@dev", "@docs"])
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_report_is_deterministic(self) -> None:
        reordered = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_owner_counted_once_per_file(self) -> None:
        report = audit_coverage("* @a @a @b\n", ["x", "y"])
        self.assertEqual(report.owner_counts, {"@a": 2, "@b": 2})

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
