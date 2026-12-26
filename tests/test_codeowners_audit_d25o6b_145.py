import unittest

from repo_ready.codeowners_audit_d25o6b_145 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\n"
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

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@a-b", "@org/team-x", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("*.py @py\n* @all\n", "src/app.py"), ("@all",))

    def test_empty_owner_rule_unassigns(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @all\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build @b\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@b",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        for content in ("/build @b\n", "/build/ @b\n"):
            self.assertEqual(owners_of(content, "build/out.o"), ("@b",))
            self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/api @d\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        content = "logs/ @l\n"
        self.assertEqual(owners_of(content, "app/logs/today.txt"), ("@l",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_star_does_not_cross_directories(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "**/tests/*.py @qa\napps/** @apps\n"
        self.assertEqual(owners_of(content, "tests/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "lib/x/tests/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "apps/web/src/main.ts"), ("@apps",))

    def test_question_mark_matches_one_character(self) -> None:
        content = "v?.txt @v\n"
        self.assertEqual(owners_of(content, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(content, "v10.txt"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# CODEOWNERS\n"
        "*.md @docs\n"
        "*.py @py\n"
        "/src/ @core @org/backend\n"
        "*.rs @rust\n"
        "/scripts/ @ops bad_handle\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "./src/util.py",
        "tools/gen.py",
        "scripts/deploy.sh",
        "Makefile",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "src/app.py": ("@core", "@org/backend"),
                "src/util.py": ("@core", "@org/backend"),
                "tools/gen.py": ("@py",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "scripts/deploy.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(rules[3], "unmatched"),),
        )
        shadowed = audit_coverage(self.CONTENT, ["src/app.py", "README.md"])
        self.assertEqual(
            shadowed.dead_rules,
            (DeadRule(rules[1], "shadowed", (4,)), DeadRule(rules[3], "unmatched")),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_counts.items()),
            [("@core", 2), ("@docs", 1), ("@org/backend", 2), ("@py", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_report_is_deterministic_across_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(OwnerRule(1, "*", ("@all",)), "unmatched"),))


if __name__ == "__main__":
    unittest.main()
