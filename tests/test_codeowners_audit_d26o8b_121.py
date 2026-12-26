import unittest

from repo_ready.codeowners_audit_d26o8b_121 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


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

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    content = "* @default\n*.js @js\n/web/ @web\n"

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners_of(self.content, "README.md"), ("@default",))
        self.assertEqual(owners_of(self.content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(self.content, "web/app.js"), ("@web",))

    def test_reordering_changes_winner(self) -> None:
        reordered = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(reordered, "web/app.js"), ("@default",))

    def test_empty_owner_rule_unassigns(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "a/b/Makefile"), ("@m",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("src/build @b\n", "lib/src/build/x"), ())
        self.assertTrue(OwnerRule(1, "src/build", ()).anchored)
        self.assertFalse(OwnerRule(1, "build/", ()).anchored)

    def test_directory_prefix_owns_descendants(self) -> None:
        self.assertEqual(owners_of("docs @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("docs/ @d\n", "docs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("/apps/** @a\n", "apps/x/y.py"), ("@a",))
        self.assertEqual(owners_of("*.py @p\n", "a/b.txt"), ())
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    content = (
        "*.md @docs\n"  # line 1: shadowed by line 4
        "/src/ @core\n"  # line 2
        "*.rs @rust\n"  # line 3: unmatched
        "* @default\n"  # line 4
        "/src/ @core @lead\n"  # line 5
        "/scripts/ bad-handle\n"  # line 6: invalid
        "/tmp/\n"  # line 7: unassigns
    )
    paths = ["src/a.py", "./src/b.py", "README.md", "docs/x.md", "tmp/cache", "scripts/run.sh"]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.content, self.paths)

    def test_assignments_are_sorted_and_resolved(self) -> None:
        self.assertEqual(
            self.audit.assignments,
            (
                ("README.md", ("@default",)),
                ("docs/x.md", ("@default",)),
                ("scripts/run.sh", ("@default",)),
                ("src/a.py", ("@core", "@lead")),
                ("src/b.py", ("@core", "@lead")),
                ("tmp/cache", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("tmp/cache",))
        self.assertEqual(audit_ownership("/src/ @core\n", ["b", "a", "src/x"]).unowned, ("a", "b"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.content)
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (5,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_are_deterministic(self) -> None:
        expected = (("@default", 3), ("@core", 2), ("@lead", 2))
        self.assertEqual(self.audit.owner_counts, expected)
        reversed_audit = audit_ownership(self.content, reversed(self.paths))
        self.assertEqual(reversed_audit, self.audit)

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.audit.coverage_percent, 83.33)
        self.assertEqual(audit_ownership("* @a\n", []).coverage_percent, 100.0)
        self.assertEqual(audit_ownership("", ["a"]).coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
