import unittest

from repo_ready.codeowners_audit_d26o7a_021 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_rules,
    resolve_owner_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = resolve_owner_rule(parse_rules(content), path)
    return rule.owners if rule else ()


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\n  docs/ @org/docs dev@example.com\n"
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

    def test_owner_validation(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com", "@a-b"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad-", "@a--b", "@org/", "dev@", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "src/web/app.js"))
        self.assertTrue(match_pattern("build", "pkg/build/out.o"))
        self.assertTrue(match_pattern("apps/", "x/apps/main.go"))
        self.assertFalse(match_pattern("*.js", "app.jsx"))

    def test_anchored_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.o"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_and_wildcards(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("/docs/", "docs"))
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**", "src/a/b/c.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file12.txt"))
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @python\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @python\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_empty_owner_rule_unowns_and_invalid_rule_is_ignored(self) -> None:
        content = "* @default\n/vendor/\n/tools/ not-a-handle\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "tools/run.sh"), ("@default",))


class TestAuditCoverage(unittest.TestCase):
    def test_reports_unowned_counts_and_coverage(self) -> None:
        content = "*.py @python @org/core\n/docs/ docs@example.com\n"
        files = ["src/b.py", "docs/guide.md", "Makefile", "src/a.py", "src/a.py"]
        report = audit_coverage(content, files)
        self.assertEqual(
            report.assignments,
            {
                "Makefile": (),
                "docs/guide.md": ("docs@example.com",),
                "src/a.py": ("@python", "@org/core"),
                "src/b.py": ("@python", "@org/core"),
            },
        )
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(
            list(report.owner_counts.items()),
            [("@org/core", 2), ("@python", 2), ("docs@example.com", 1)],
        )
        self.assertEqual(report.coverage_percent, 75.0)

    def test_coverage_rounding_and_empty_list(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @python\n/src/ @src\n/missing/ @ghost\n* @default\n"
        report = audit_coverage(content, ["src/a.py", "README.md"])
        rules = parse_rules(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )
        self.assertEqual(report.unowned, ())

    def test_rule_winning_for_some_files_is_not_dead(self) -> None:
        report = audit_coverage("* @default\n*.py @python\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_reports_invalid_owner_handles(self) -> None:
        content = "* @ok bad-handle\n/docs/ @org/docs @-nope\n"
        report = audit_coverage(content, ["docs/a.md", "x.txt"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(1, "*", "bad-handle"),
                InvalidOwner(2, "/docs/", "@-nope"),
            ),
        )
        self.assertEqual(report.unowned, ("docs/a.md", "x.txt"))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_output_is_deterministic(self) -> None:
        content = "* @b @a\n"
        first = audit_coverage(content, ["z", "y", "x"])
        second = audit_coverage(content, ["x", "z", "y"])
        self.assertEqual(first, second)
        self.assertEqual(list(first.assignments), ["x", "y", "z"])
        self.assertEqual(list(first.owner_counts), ["@a", "@b"])


if __name__ == "__main__":
    unittest.main()
