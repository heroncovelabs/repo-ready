import unittest

from repo_ready.codeowners_audit_d25o4_021 import (
    DeadRule,
    InvalidHandle,
    OwnerRule,
    audit_ownership,
    effective_owners,
    is_valid_handle,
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


class TestHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com", "@a-b"):
            self.assertTrue(is_valid_handle(handle), handle)
        for handle in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_handle(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversed_changes_winner(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n*.js @js\n", "web/app.js"), ("@js",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_handle_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "src/build/out.o"), ("@b",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "src/build/out.o"), ())
        self.assertEqual(owners_of("src/build @b\n", "src/build/out.o"), ("@b",))
        self.assertEqual(owners_of("src/build @b\n", "lib/src/build/x"), ())

    def test_directory_prefix_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "app/logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())

    def test_single_star_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/guide/intro.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "a/b/c.py"), ("@py",))
        self.assertEqual(owners_of("file?.txt @q\n", "file1.txt"), ("@q",))
        self.assertEqual(owners_of("file?.txt @q\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x"), ("@ops",))
        self.assertEqual(owners_of("/apps/** @apps\n", "apps/a/b.c"), ("@apps",))
        self.assertEqual(owners_of("a/**/z @z\n", "a/z"), ("@z",))
        self.assertEqual(owners_of("a/**/z @z\n", "a/b/c/z"), ("@z",))

    def test_anchored_property(self) -> None:
        self.assertTrue(OwnerRule(1, "/build", ()).anchored)
        self.assertTrue(OwnerRule(1, "src/build/", ()).anchored)
        self.assertFalse(OwnerRule(1, "build/", ()).anchored)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "*.js @js\n"
        "/docs/ @docs\n"
        "*.md @writers\n"
        "/web/ @web @js\n"
        "/missing/ @ghost\n"
        "/scripts/ bad-handle\n"
        "/vendor/\n"
    )
    FILES = [
        "web/app.js",
        "docs/intro.md",
        "README.md",
        "src/main.py",
        "vendor/lib.c",
        "scripts/run.sh",
        "./web/app.js",
    ]

    def setUp(self) -> None:
        self.report = audit_ownership(self.CONTENT, self.FILES)

    def test_assignments_and_unowned_files(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ("@writers",)),
                ("docs/intro.md", ("@writers",)),
                ("web/app.js", ("@web", "@js")),
            ),
        )
        self.assertEqual(
            self.report.unowned, ("scripts/run.sh", "src/main.py", "vendor/lib.c")
        )

    def test_dead_rules(self) -> None:
        rules = parse_rules(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (3,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_handles(self) -> None:
        self.assertEqual(self.report.invalid_handles, (InvalidHandle(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts, (("@js", 1), ("@web", 1), ("@writers", 2))
        )
        self.assertEqual(self.report.total_files, 6)
        self.assertEqual(self.report.coverage_percent, 50.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.FILES)), self.report)

    def test_duplicate_owner_counted_once_per_file(self) -> None:
        report = audit_ownership("* @a @a\n", ["x", "y"])
        self.assertEqual(report.owner_counts, (("@a", 2),))

    def test_empty_inputs(self) -> None:
        report = audit_ownership("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_ownership("", ["a.txt"]).unowned, ("a.txt",))
        self.assertEqual(audit_ownership("* @a\n", ["a", "b", "c"]).coverage_percent, 100.0)
        self.assertEqual(audit_ownership("a @a\n", ["a", "b", "c"]).coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
