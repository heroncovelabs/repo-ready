import unittest

from repo_ready.codeowners_audit_d26o7c_133 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "tool.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "pkg/build/out.o"), ("@b",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "pkg/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "site/docs/api/index.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs/a.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("*.md @d\n", "deep/dir/a.md"), ("@d",))

    def test_double_star_and_question_mark(self) -> None:
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/a/b/test_x.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/test_x.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/test_xy.py"), ())
        self.assertEqual(owners_of("/lib/** @l\n", "lib/a/b.c"), ("@l",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.js @web\n"
        "* @core\n"
        "/docs/ @docs dev@example.com\n"
        "*.rs @rust\n"
        "/scripts/ bad-handle\n"
        "/generated/\n"
    )
    FILES = [
        "main.py",
        "web/app.js",
        "docs/guide.md",
        "docs/guide.md",
        "generated/schema.py",
        "scripts/run.sh",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("docs/guide.md", ("@docs", "dev@example.com")),
                ("generated/schema.py", ()),
                ("main.py", ("@core",)),
                ("scripts/run.sh", ("@core",)),
                ("web/app.js", ("@core",)),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("generated/schema.py",))

    def test_dead_rules(self) -> None:
        rules = {rule.line: rule for rule in self.report.rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (3,)),
                DeadRule(rules[5], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@core", 3), ("@docs", 1), ("dev@example.com", 1)),
        )
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounding_and_empty_list(self) -> None:
        report = audit_coverage("a @x\nb @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(report.unowned, ("c",))
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_no_codeowners_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.py"])
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
