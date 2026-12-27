import unittest

from repo_ready.codeowners_audit_d27o9a_121 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py-team  # inline note\n   # indented comment\ndocs/ @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            (Rule(3, "*.py", ("@py-team",)), Rule(5, "docs/", ("@docs",))),
        )

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (Rule(1, "vendor/", ()),))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rule = Rule(1, "build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))
        self.assertTrue(rule.matches("pkg/build"))
        self.assertFalse(rule.matches("pkg/builder.py"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        for pattern in ("/build", "/build/", "src/build"):
            with self.subTest(pattern=pattern):
                rule = Rule(1, pattern, ("@a",))
                self.assertFalse(rule.matches("pkg/build/out.o"))
        self.assertTrue(Rule(1, "/build", ("@a",)).matches("build/out.o"))
        self.assertTrue(Rule(1, "src/build", ("@a",)).matches("src/build/x.c"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        rule = Rule(1, "/docs/", ("@a",))
        self.assertTrue(rule.matches("docs/a/b/c.md"))
        self.assertFalse(rule.matches("docs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(Rule(1, "*.js", ("@a",)).matches("web/app/main.js"))
        self.assertFalse(Rule(1, "*.js", ("@a",)).matches("web/main.jsx"))
        star = Rule(1, "docs/*", ("@a",))
        self.assertTrue(star.matches("docs/intro.md"))
        self.assertFalse(star.matches("docs/guide/intro.md"))
        self.assertTrue(Rule(1, "file?.txt", ("@a",)).matches("file1.txt"))
        self.assertFalse(Rule(1, "file?.txt", ("@a",)).matches("file/.txt"))
        double = Rule(1, "**/logs", ("@a",))
        self.assertTrue(double.matches("logs/x.log"))
        self.assertTrue(double.matches("a/b/logs/x.log"))
        self.assertTrue(Rule(1, "src/**/test_*.py", ("@a",)).matches("src/a/b/test_x.py"))
        self.assertTrue(Rule(1, "/src/**", ("@a",)).matches("src/a/b.py"))

    def test_normalizes_paths(self) -> None:
        self.assertTrue(Rule(1, "/src/", ("@a",)).matches("./src\\main.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(effective_rule(rules, "README.md").owners, ("@all",))
        self.assertEqual(effective_rule(rules, "src/app.py").owners, ("@py",))
        self.assertEqual(effective_rule(rules, "src/legacy/old.py").owners, ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(effective_rule(rules, "src/legacy/old.py").owners, ("@py",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(effective_rule(rules, "a.py").owners, ("@all",))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(effective_rule(parse_codeowners("/docs/ @d\n"), "src/a.py"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@octocat", "@my-org/core_team", "dev@example.com"):
            with self.subTest(owner=owner):
                self.assertTrue(is_valid_owner(owner))
        for owner in ("octocat", "@-bad", "@bad-", "@a--b", "@org/", "dev@", "@" + "a" * 40):
            with self.subTest(owner=owner):
                self.assertFalse(is_valid_owner(owner))


class TestAudit(unittest.TestCase):
    TEXT = (
        "# ownership rules\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "/src/api/ @api\n"
        "/missing/ @ghost\n"
        "*.cfg bad_handle\n"
        "/src/generated/\n"
    )
    FILES = [
        "README.md",
        "src/main.py",
        "src/api/routes.py",
        "src/api/schema.py",
        "src/generated/models.py",
        "tools/run.sh",
        "./src/main.py",
        "setup.cfg",
    ]

    def setUp(self) -> None:
        self.report = audit(self.TEXT, self.FILES)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners,
            (
                ("README.md", ("@docs",)),
                ("setup.cfg", ()),
                ("src/api/routes.py", ("@api",)),
                ("src/api/schema.py", ("@api",)),
                ("src/generated/models.py", ()),
                ("src/main.py", ("@core",)),
                ("tools/run.sh", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(
            self.report.unowned, ("setup.cfg", "src/generated/models.py", "tools/run.sh")
        )

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(by_line[4], "shadowed"), DeadRule(by_line[6], "no-match")),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, (("@api", 2), ("@core", 1), ("@docs", 1)))
        self.assertEqual(self.report.coverage_percent, 57.14)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit(self.TEXT, reversed(self.FILES)), self.report)

    def test_accepts_parsed_rules(self) -> None:
        self.assertEqual(audit(parse_codeowners(self.TEXT), self.FILES), self.report)

    def test_empty_inputs(self) -> None:
        report = audit("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owners, ())
        no_rules = audit("# nothing\n", ["a.py"])
        self.assertEqual(no_rules.unowned, ("a.py",))
        self.assertEqual(no_rules.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
