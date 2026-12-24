import unittest

from repo_ready.codeowners_audit_d24a6_190 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py-team  # trailing comment\ndocs/\\#notes @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [
                OwnerRule(line=3, pattern="*.py", owners=("@py-team",)),
                OwnerRule(line=4, pattern="docs/#notes", owners=("@docs",)),
            ],
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/")[0].owners, ())


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        rule = OwnerRule(1, "/build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))
        nested = OwnerRule(2, "src/app", ("@a",))
        self.assertTrue(nested.matches("src/app/main.py"))
        self.assertFalse(nested.matches("lib/src/app/main.py"))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        rule = OwnerRule(1, "/docs/", ("@a",))
        self.assertTrue(rule.matches("docs/guide/intro.md"))
        self.assertFalse(rule.matches("docs"))
        self.assertFalse(rule.matches("docsite/index.md"))

    def test_glob_wildcards(self) -> None:
        star = OwnerRule(1, "*.js", ("@a",))
        self.assertTrue(star.matches("web/app.js"))
        self.assertFalse(star.matches("web/app.jsx"))
        children = OwnerRule(2, "docs/*", ("@a",))
        self.assertTrue(children.matches("docs/readme.md"))
        self.assertFalse(children.matches("docs/api/index.md"))
        question = OwnerRule(3, "v?.txt", ("@a",))
        self.assertTrue(question.matches("v1.txt"))
        self.assertFalse(question.matches("v10.txt"))
        double = OwnerRule(4, "**/logs", ("@a",))
        self.assertTrue(double.matches("logs/a.log"))
        self.assertTrue(double.matches("a/b/logs/c.log"))
        deep = OwnerRule(5, "src/**/test_*.py", ("@a",))
        self.assertTrue(deep.matches("src/test_x.py"))
        self.assertTrue(deep.matches("src/a/b/test_x.py"))
        self.assertFalse(deep.matches("lib/test_x.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @python\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@python",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @python\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@python",))

    def test_later_rule_without_owners_unowns(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@-bad", "@org/", "@a--b", "user@host"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    TEXT = (
        "# CODEOWNERS\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "*.md @writers\n"
        "/tools/ not-a-handle\n"
        "/vendor/\n"
    )
    FILES = [
        "README.md",
        "src/main.py",
        "src/api/routes.py",
        "src/api/schema.py",
        "scripts/deploy.sh",
        "vendor/lib.c",
    ]

    def setUp(self) -> None:
        self.rules = parse_codeowners(self.TEXT)
        self.audit = audit_codeowners(self.rules, self.FILES)

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("scripts/deploy.sh", "vendor/lib.c"))

    def test_dead_rules(self) -> None:
        by_line = {rule.line: rule for rule in self.rules}
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(by_line[2], "shadowed", (5,)),
                DeadRule(by_line[6], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(6, "not-a-handle"),))

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.audit.owner_file_counts, {"@api": 2, "@core": 3, "@writers": 1}
        )
        self.assertEqual(list(self.audit.owner_file_counts), ["@api", "@core", "@writers"])
        self.assertEqual(self.audit.coverage_percent, 66.67)

    def test_effective_owners_are_sorted_and_deterministic(self) -> None:
        reordered = audit_codeowners(self.rules, reversed(self.FILES))
        self.assertEqual(reordered, self.audit)
        self.assertEqual(list(self.audit.owners_by_path), sorted(self.FILES))
        self.assertEqual(self.audit.owners_by_path["src/api/routes.py"], ("@api", "@core"))

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_codeowners(self.rules, [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())
        self.assertTrue(all(dead.reason == "unmatched" for dead in audit.dead_rules))


if __name__ == "__main__":
    unittest.main()
