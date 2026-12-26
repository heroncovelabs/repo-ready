import unittest

from repo_ready.codeowners_audit_d25o6b_033 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header comment\n\n*.py @py-team  # trailing comment\n   \n/docs/ @org/docs\n"
        )
        self.assertEqual(
            rules,
            (Rule(3, "*.py", ("@py-team",)), Rule(5, "/docs/", ("@org/docs",))),
        )

    def test_escaped_hash_pattern(self) -> None:
        (rule,) = parse_codeowners("\\#notes @alice\n")
        self.assertTrue(rule.matches("#notes"))

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (Rule(1, "vendor/", ()),))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/out.txt"))
        self.assertTrue(pattern_matches("build/", "src/build/out.txt"))
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.txt"))
        self.assertFalse(pattern_matches("/build/", "src/build/out.txt"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertFalse(pattern_matches("build/", "build"))
        self.assertTrue(pattern_matches("/src", "src/a/b.py"))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/readme.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("*", "any/depth/file.txt"))

    def test_double_star_and_question_mark(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("/apps/**", "apps/x/y/z.py"))
        self.assertTrue(pattern_matches("docs/**/*.md", "docs/a/b/c.md"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @python\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @python\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_empty_owner_rule_unassigns(self) -> None:
        self.assertEqual(owners_of("* @everyone\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_rule_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @everyone\n*.py bob\n", "x.py"), ("@everyone",))


class TestOwnerValidation(unittest.TestCase):
    def test_handles(self) -> None:
        for handle in ("@alice", "@a-b", "@org/team-x", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@bad-", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# repository owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "*.py @python\n"
        "/tools/ not-a-handle\n"
        "/missing/ @ghost\n"
    )
    FILES = [
        "src/api/routes.py",
        "README.md",
        "src/main.py",
        "scripts/deploy.sh",
        "tools/gen.sh",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "src/api/routes.py": ("@python",),
                "src/main.py": ("@python",),
                "tools/gen.sh": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/deploy.sh", "tools/gen.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(by_line[3], "shadowed", (5,)),
                DeadRule(by_line[4], "shadowed", (5,)),
                DeadRule(by_line[7], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@docs": 1, "@python": 2})
        self.assertEqual(list(self.report.owner_counts), ["@docs", "@python"])
        self.assertEqual(self.report.total, 5)
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_multiple_owners_each_counted(self) -> None:
        report = audit_coverage("* @a @b\n/x/ @b\n", ["x/1", "y/2", "z"])
        self.assertEqual(report.owner_counts, {"@a": 2, "@b": 3})
        self.assertEqual(report.coverage_percent, 100.0)

    def test_coverage_rounding_and_empty(self) -> None:
        report = audit_coverage("/a/ @a\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
