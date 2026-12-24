import unittest

from repo_ready.codeowners_audit_d24a6_251 import (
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
    def test_skips_comments_and_keeps_order(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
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

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        for handle in ("@alice", "@my-org/web_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "dev@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_order_reversed_changes_winner(self) -> None:
        content = "/src/ @src\n*.js @js\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@everyone",))

    def test_ownerless_rule_unsets_owners(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.md not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("docs/ @d\n", "a/b/docs/x.md"), ("@d",))
        self.assertEqual(owners_of("Makefile @m\n", "tools/Makefile"), ("@m",))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/docs/ @d\n", "docs/x.md"), ("@d",))
        self.assertEqual(owners_of("/docs/ @d\n", "a/docs/x.md"), ())
        self.assertEqual(owners_of("apps/web @w\n", "apps/web/index.ts"), ("@w",))
        self.assertEqual(owners_of("apps/web @w\n", "x/apps/web/index.ts"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "pkg/mod.py"), ("@py",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("docs/** @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("src/*.c @c\n", "src/sub/main.c"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# repository owners\n"
        "*.md @docs\n"
        "* @core\n"
        "/src/ @backend @org/reviewers\n"
        "*.rs @rust\n"
        "/vendor/\n"
        "/scripts/ bad-handle\n"
    )
    FILES = [
        "src/main.py",
        "src/util.py",
        "README.md",
        "vendor/lib.c",
        "scripts/run.sh",
        "src/main.py",
    ]

    def test_assignments_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.assignments,
            (
                ("README.md", ("@core",)),
                ("scripts/run.sh", ("@core",)),
                ("src/main.py", ("@backend", "@org/reviewers")),
                ("src/util.py", ("@backend", "@org/reviewers")),
                ("vendor/lib.c", ()),
            ),
        )
        self.assertEqual(report.unowned, ("vendor/lib.c",))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(2, "*.md", "shadowed", (3,)),
                DeadRule(5, "*.rs", "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owner_counts,
            (("@backend", 2), ("@core", 2), ("@org/reviewers", 2)),
        )
        self.assertEqual(report.total, 5)
        self.assertEqual(report.coverage_percent, 80.0)

    def test_result_is_independent_of_input_order(self) -> None:
        forward = audit_coverage(self.CONTENT, self.FILES)
        backward = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(forward, backward)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.py", "b/c.py"])
        self.assertEqual(report.unowned, ("a.py", "b/c.py"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @core\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_coverage_is_rounded(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
