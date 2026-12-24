import unittest

from repo_ready.codeowners_audit_d24a6_278 import (
    DeadRule,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# leading comment\n\n*.py @py  # trailing comment\n"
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
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build"))
        self.assertTrue(match_pattern("build", "a/b/build/out.o"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))
        self.assertTrue(match_pattern("src/api", "src/api/v1/handler.py"))
        self.assertFalse(match_pattern("src/api", "lib/src/api/handler.py"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("logs/", "app/logs/today.txt"))
        self.assertFalse(match_pattern("logs/", "app/logs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/index.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/main.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/main.py"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/tests", "a/b/tests/test_x.py"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("src/**/*.py", "src/main.py"))
        self.assertTrue(match_pattern("src/**/*.py", "src/a/b/main.py"))
        self.assertFalse(match_pattern("src/**/*.py", "lib/main.py"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad--name", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "*.py @py\n"  # line 1: shadowed by line 3 for every .py file
        "/docs/ @docs\n"  # line 2
        "/src/ @core @py\n"  # line 3
        "*.rs @rust\n"  # line 4: matches nothing
        "/scripts/ bogus\n"  # line 5: invalid handle
    )
    FILES = ["src/b.py", "src/a.py", "docs/index.md", "README.md", "scripts/run.sh", "src/a.py"]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": (),
                "docs/index.md": ("@docs",),
                "scripts/run.sh": (),
                "src/a.py": ("@core", "@py"),
                "src/b.py": ("@core", "@py"),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_rules(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(rules[0], "shadowed", (3,)), DeadRule(rules[3], "unmatched")),
        )

    def test_invalid_owner_rules(self) -> None:
        self.assertEqual(
            self.report.invalid_rules, (OwnerRule(5, "/scripts/", ("bogus",)),)
        )
        self.assertEqual(self.report.invalid_rules[0].invalid_owners, ("bogus",))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@core": 2, "@docs": 1, "@py": 2})
        self.assertEqual(list(self.report.owner_counts), ["@core", "@docs", "@py"])
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounding_and_empty_input(self) -> None:
        report = audit_coverage("/a @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
