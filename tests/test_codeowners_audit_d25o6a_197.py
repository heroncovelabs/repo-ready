import unittest

from repo_ready.codeowners_audit_d25o6a_197 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py  # inline comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (OwnerRule(1, "vendor/", ()),))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_matches_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.js"))
        self.assertTrue(match_pattern("apps/", "lib/apps/x.js"))
        self.assertFalse(match_pattern("apps/", "apps"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/readme.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("docs/**/*.md", "docs/c.md"))
        self.assertTrue(match_pattern("/src/**", "src/a/b.py"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestResolveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.js @js\n/web/ @web\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "lib/a.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "web/a.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/web/ @web\n*.js @js\n")
        self.assertEqual(resolve_owners(rules, "web/a.js"), ("@js",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py @bad!handle\n")
        self.assertEqual(resolve_owners(rules, "x.py"), ("@all",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@" + "a" * 40, "@org/", "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAuditOwnership(unittest.TestCase):
    CONTENT = (
        "# CODEOWNERS\n"
        "*.py @py-team\n"
        "/docs/ @docs dev@example.com\n"
        "/src/ @core\n"
        "*.txt @bad_handle\n"
        "/legacy/ @old\n"
    )
    PATHS = ["src/app.py", "src/util.py", "docs/index.md", "scripts/run.sh", "notes.txt"]

    def setUp(self) -> None:
        self.report = audit_ownership(self.CONTENT, self.PATHS)

    def test_effective_owners_sorted_by_path(self) -> None:
        self.assertEqual(
            self.report.owners,
            (
                ("docs/index.md", ("@docs", "dev@example.com")),
                ("notes.txt", ()),
                ("scripts/run.sh", ()),
                ("src/app.py", ("@core",)),
                ("src/util.py", ("@core",)),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("notes.txt", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "@bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@core", 2), ("@docs", 1), ("dev@example.com", 1)),
        )
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        shuffled = list(reversed(self.PATHS)) + ["src/app.py"]
        self.assertEqual(audit_ownership(self.CONTENT, shuffled), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_ownership("/a/ @a\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
