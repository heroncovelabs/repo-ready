import unittest

from repo_ready.codeowners_audit_d25o3_097 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_handle,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\n  docs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/orphan\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/orphan", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build @ops\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "pkg/build/out.txt"), ("@ops",))
        self.assertFalse(parse_rules(content)[0].anchored)

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for pattern in ("/build", "src/build"):
            with self.subTest(pattern=pattern):
                rule = parse_rules(f"{pattern} @ops\n")[0]
                self.assertTrue(rule.anchored)
        self.assertEqual(owners_of("/build @ops\n", "build/out.txt"), ("@ops",))
        self.assertEqual(owners_of("/build @ops\n", "pkg/build/out.txt"), ())
        self.assertEqual(owners_of("src/build @ops\n", "x/src/build/a"), ())

    def test_directory_prefix_owns_nested_files_only(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b/c.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.js @web\n", "a/b/app.js"), ("@web",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("file?.txt @q\n", "file1.txt"), ("@q",))
        self.assertEqual(owners_of("file?.txt @q\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("src/**/test.py @t\n", "src/test.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test.py @t\n", "src/a/b/test.py"), ("@t",))
        self.assertEqual(owners_of("/apps/** @a\n", "apps/x/y.go"), ("@a",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_later_rule_without_owners_unowns(self) -> None:
        content = "* @everyone\n/generated/\n"
        self.assertEqual(owners_of(content, "generated/a.py"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@everyone",))


class TestHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            with self.subTest(handle=handle):
                self.assertTrue(is_valid_handle(handle))
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            with self.subTest(handle=handle):
                self.assertFalse(is_valid_handle(handle))


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# python fallback, fully overridden below\n"
        "*.py @py\n"
        "/src/ @core @org/reviewers\n"
        "/tests/ @qa\n"
        "/vendor/ @ghost\n"
        "/docs/ @docs bad-handle\n"
        "/src/generated/\n"
    )
    FILES = [
        "src/app.py",
        "src/util.py",
        "src/generated/schema.py",
        "tests/test_app.py",
        "docs/index.md",
        "README.md",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": (),
                "docs/index.md": (),
                "src/app.py": ("@core", "@org/reviewers"),
                "src/generated/schema.py": (),
                "src/util.py": ("@core", "@org/reviewers"),
                "tests/test_app.py": ("@qa",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(
            self.report.unowned,
            ("README.md", "docs/index.md", "src/generated/schema.py"),
        )

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(2, "*.py", "shadowed", (3, 4, 7)),
                DeadRule(5, "/vendor/", "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_counts.items()),
            [("@core", 2), ("@org/reviewers", 2), ("@qa", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 50.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_fully_owned_repository_has_no_findings(self) -> None:
        report = audit_coverage("* @everyone\n", ["a.py", "b/c.md"])
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.owner_counts, {"@everyone": 2})
        self.assertEqual(report.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
