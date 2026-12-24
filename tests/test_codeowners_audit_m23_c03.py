import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing\n"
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

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build.py @tools\n"
        self.assertEqual(owners_of(content, "build.py"), ("@tools",))
        self.assertEqual(owners_of(content, "pkg/sub/build.py"), ("@tools",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        content = "/build.py @tools\nsrc/app @app\n"
        self.assertEqual(owners_of(content, "build.py"), ("@tools",))
        self.assertEqual(owners_of(content, "pkg/build.py"), ())
        self.assertEqual(owners_of(content, "src/app/main.py"), ("@app",))
        self.assertEqual(owners_of(content, "lib/src/app/main.py"), ())

    def test_anchored_property(self) -> None:
        self.assertFalse(OwnerRule(1, "*.md", ()).anchored)
        self.assertFalse(OwnerRule(1, "logs/", ()).anchored)
        self.assertTrue(OwnerRule(1, "/README", ()).anchored)
        self.assertTrue(OwnerRule(1, "docs/*.md", ()).anchored)

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs/a/b.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "app/logs/x.log"), ("@ops",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "*.js @web\nsrc/**/test_?.py @qa\napps/** @apps\n"
        self.assertEqual(owners_of(content, "a/b/index.js"), ("@web",))
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())
        self.assertEqual(owners_of(content, "apps/one/two/main.go"), ("@apps",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "main.py"), ("@everyone",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "me@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global default\n"
        "* @everyone\n"
        "*.py @py\n"
        "src/util.py @util\n"
        "/src/ @core @py\n"
        "/missing/ @ghost\n"
        "docs/ @docs bad handle\n"
        "/vendor/\n"
    )
    FILES = [
        "src/app.py",
        "src/util.py",
        "./README.md",
        "tests/test_app.py",
        "vendor/lib.c",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": ("@everyone",),
                "src/app.py": ("@core", "@py"),
                "src/util.py": ("@core", "@py"),
                "tests/test_app.py": ("@py",),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.c",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[4], "no-match"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(
            self.report.invalid_owners,
            (InvalidOwner(7, "bad"), InvalidOwner(7, "handle")),
        )

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@core", 2), ("@everyone", 1), ("@py", 3)],
        )
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_report_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounds_and_handles_empty_list(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_fully_unowned_without_codeowners(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.py"])
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.owner_file_counts, {})
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
