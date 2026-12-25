import unittest

from repo_ready.codeowners_audit_d25o1_140 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing comment\n"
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

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertTrue(match_pattern("logs/", "a/logs/today.txt"))
        self.assertFalse(match_pattern("logs/", "logs"))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("docs/**/*.md", "docs/a.md"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/x/y/a.md"))
        self.assertTrue(match_pattern("**/tests", "a/b/tests/t.py"))
        self.assertTrue(match_pattern("assets/**", "assets/img/logo.png"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("v?.txt", "v10.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/run.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/run.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @py not-a-handle\n", "a.py"), ("@all",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global fallback is intentionally missing\n"
        "*.py @py\n"
        "/src/ @src @lead\n"
        "/docs/ @docs\n"
        "*.rs @rust\n"
        "/scripts/ @ops bad_handle\n"
    )
    FILES = [
        "src/b.py",
        "./src/a.py",
        "docs/index.md",
        "README.md",
        "tools/x.py",
        "scripts/run.sh",
        "src/a.py",
    ]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": (),
                "docs/index.md": ("@docs",),
                "scripts/run.sh": (),
                "src/a.py": ("@src", "@lead"),
                "src/b.py": ("@src", "@lead"),
                "tools/x.py": ("@py",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(5, "*.rs", "unmatched"),),
        )

    def test_shadowed_rule_lists_overriding_lines(self) -> None:
        report = audit_codeowners("/src/ @src\n*.py @py\n*.txt @docs\n", ["src/a.py", "src/b.txt"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/", "shadowed", (2, 3)),))

    def test_invalid_owners(self) -> None:
        self.assertEqual(
            self.report.invalid_owners,
            (InvalidOwner(6, "/scripts/", "bad_handle"),),
        )

    def test_owner_counts_are_sorted_by_owner(self) -> None:
        self.assertEqual(
            list(self.report.owner_counts.items()),
            [("@docs", 1), ("@lead", 2), ("@py", 1), ("@src", 2)],
        )

    def test_coverage_percentage(self) -> None:
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_full_and_empty_coverage(self) -> None:
        self.assertEqual(audit_codeowners("* @all\n", ["a", "b/c"]).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_codeowners("* @all\n", []).coverage_percent, 100.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.CONTENT, reversed(self.FILES)), self.report)


if __name__ == "__main__":
    unittest.main()
