import unittest

from repo_ready.codeowners_audit_d24e1_275 import (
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
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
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

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@user", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("user", "@-bad", "@org/", "dev@", "@a--b"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.py not-a-handle\n", "a.py"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "src/build/out.o"), ("@b",))

    def test_leading_slash_anchors_at_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "src/build/out.o"), ())

    def test_inner_slash_anchors_at_root(self) -> None:
        self.assertEqual(owners_of("app/core @c\n", "app/core/x.py"), ("@c",))
        self.assertEqual(owners_of("app/core @c\n", "lib/app/core/x.py"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "a/logs/today.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/api/ref.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.md @d\n", "a/b/README.md"), ("@d",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/tests @t\n", "a/b/tests/x.py"), ("@t",))
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.py"), ("@s",))
        self.assertEqual(owners_of("/src/*.py @s\n", "src/a/b.py"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/docs/ @docs\n"
        "*.py @org/python dev@example.com\n"
        "*.rs @rust\n"
        "/web/ bad-handle\n"
        "/vendor/\n"
    )
    FILES = ["src/b.py", "src/a.py", "docs/index.md", "README.md", "vendor/x.c", "src/a.py"]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ()),
                ("docs/index.md", ("@docs",)),
                ("src/a.py", ("@org/python", "dev@example.com")),
                ("src/b.py", ("@org/python", "dev@example.com")),
                ("vendor/x.c", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "vendor/x.c"))

    def test_dead_rules(self) -> None:
        rules = parse_rules(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(rules[0], "shadowed", (4,)), DeadRule(rules[3], "no-match")),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@docs", 1), ("@org/python", 2), ("dev@example.com", 2)),
        )
        self.assertEqual(self.report.total, 5)
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_report_is_deterministic(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_coverage("/a @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)

    def test_path_escaping_repository_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @x\n", ["../outside"])


if __name__ == "__main__":
    unittest.main()
