import unittest

from repo_ready.codeowners_audit_d26o7c_157 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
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
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n*.js @js\n", "web/app.js"), ("@js",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build"))
        self.assertTrue(match_pattern("build", "src/build/out.o"))
        self.assertTrue(match_pattern("*.py", "a/b/c.py"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("src/api", "src/api/v1.py"))
        self.assertFalse(match_pattern("src/api", "lib/src/api/v1.py"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("logs/", "app/logs/today.txt"))
        self.assertFalse(match_pattern("logs/", "logs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertTrue(match_pattern("/src/?.c", "src/a.c"))
        self.assertFalse(match_pattern("/src/*.c", "src/sub/a.c"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/c.md"))
        self.assertTrue(match_pattern("/apps/**", "apps/web/index.ts"))
        self.assertFalse(match_pattern("/apps/**", "lib/apps/index.ts"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@alice", "@a-b", "@org/team_x", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "*.md @docs\n"  # 1: shadowed by line 4 for every match
        "/src/ @core @alice\n"  # 2
        "/missing/ @ghost\n"  # 3: matches nothing
        "*.md @writers\n"  # 4
        "/src/legacy/ bogus\n"  # 5: invalid owner, ignored
        "/src/gen/\n"  # 6: explicitly unowned
    )
    FILES = [
        "src/main.py",
        "README.md",
        "src/legacy/old.py",
        "src/gen/out.py",
        "scripts/run.sh",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": ("@writers",),
                "scripts/run.sh": (),
                "src/gen/out.py": (),
                "src/legacy/old.py": ("@core", "@alice"),
                "src/main.py": ("@core", "@alice"),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/run.sh", "src/gen/out.py"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_rule_winning_some_files_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @core\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "bogus"),))

    def test_owner_counts_are_sorted(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@alice": 2, "@core": 2, "@writers": 1})
        self.assertEqual(list(self.report.owner_counts), sorted(self.report.owner_counts))

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.report.coverage_percent, 60.0)
        self.assertEqual(audit_coverage("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual([dead.reason for dead in report.dead_rules], ["unmatched"])

    def test_is_deterministic(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)


if __name__ == "__main__":
    unittest.main()
