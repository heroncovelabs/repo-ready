import unittest

from repo_ready.codeowners_audit_d25o5_084 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_rules,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n\\#notes @me\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md not-a-handle\n", "a.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.o"))
        self.assertTrue(match_pattern("build", "src/build/out.o"))
        self.assertTrue(match_pattern("*.py", "a/b/c.py"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))
        self.assertTrue(match_pattern("src/build", "src/build/out.o"))
        self.assertFalse(match_pattern("src/build", "lib/src/build/out.o"))

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("docs/", "docsite/a.md"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("*", "deep/nested/file"))

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertTrue(match_pattern("/src/?.c", "src/a.c"))
        self.assertFalse(match_pattern("/src/*.c", "src/sub/a.c"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("/src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(match_pattern("/src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(match_pattern("/assets/**", "assets/img/logo.png"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "x" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# repository owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "*.md @writers\n"
        "/tools/ bad-handle\n"
    )
    FILES = [
        "src/api/routes.py",
        "src/main.py",
        "README.md",
        "src/api/routes.py",
        "tools/run.sh",
        "Makefile",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("Makefile", ()),
                ("README.md", ("@writers",)),
                ("src/api/routes.py", ("@api", "@core")),
                ("src/main.py", ("@core",)),
                ("tools/run.sh", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "tools/run.sh"))

    def test_shadowed_rule_is_dead(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(OwnerRule(2, "*.md", ("@docs",)), (5,)),),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        dead_lines = [dead.rule.line for dead in self.report.dead_rules]
        self.assertNotIn(3, dead_lines)

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(
            self.report.invalid_owners, (InvalidOwner(6, "/tools/", "bad-handle"),)
        )

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts, (("@core", 2), ("@api", 1), ("@writers", 1))
        )
        self.assertEqual(self.report.total_files, 5)
        self.assertEqual(self.report.owned_files, 3)
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_report_is_deterministic_across_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_empty_file_list_has_full_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
