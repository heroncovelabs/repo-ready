import unittest

from repo_ready.codeowners_audit_d25o4_169 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
    rule_matches,
)


class ParseCodeownersTestCase(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @docs\ndocs/\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                CodeownersRule(3, "*.py", ("@py-team",)),
                CodeownersRule(4, "#notes", ("@docs",)),
                CodeownersRule(5, "docs/", ()),
            ),
        )

    def test_owner_validation(self) -> None:
        for owner in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(owner), owner)


class RuleMatchesTestCase(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(rule_matches("*.js", "app.js"))
        self.assertTrue(rule_matches("*.js", "src/web/app.js"))
        self.assertTrue(rule_matches("build", "pkg/build/out.txt"))
        self.assertFalse(rule_matches("*.js", "app.jsx"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(rule_matches("/build", "build/out.txt"))
        self.assertFalse(rule_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(rule_matches("src/app", "src/app/main.py"))
        self.assertFalse(rule_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_and_wildcards(self) -> None:
        self.assertTrue(rule_matches("docs/", "docs/a/b.md"))
        self.assertTrue(rule_matches("docs/", "x/docs/b.md"))
        self.assertFalse(rule_matches("docs/", "docs"))
        self.assertTrue(rule_matches("docs/*", "docs/a.md"))
        self.assertFalse(rule_matches("docs/*", "docs/a/b.md"))
        self.assertTrue(rule_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(rule_matches("src/**/test_?.py", "src/test_a.py"))
        self.assertTrue(rule_matches("src/**/test_?.py", "src/a/b/test_b.py"))
        self.assertFalse(rule_matches("src/**/test_?.py", "src/test_ab.py"))
        self.assertTrue(rule_matches("*", "any/path.txt"))
        self.assertTrue(rule_matches("/", "any/path.txt"))


class ResolveOwnersTestCase(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "tools/a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@py",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @all\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@all",))


class AuditCodeownersTestCase(unittest.TestCase):
    def test_full_report(self) -> None:
        content = (
            "# owners\n"
            "/docs/ @docs\n"
            "*.py @py @core\n"
            "src/ @core\n"
            "*.rs @rust\n"
            "/scripts/ bogus\n"
        )
        files = ["src/a.py", "./src/b.py", "src/a.py", "tools/x.py", "docs/i.md", "README"]
        report = audit_codeowners(content, files)

        self.assertEqual(
            report.owners,
            {
                "README": (),
                "docs/i.md": ("@docs",),
                "src/a.py": ("@core",),
                "src/b.py": ("@core",),
                "tools/x.py": ("@py", "@core"),
            },
        )
        self.assertEqual(report.unowned, ("README",))
        self.assertEqual(report.owner_file_counts, {"@core": 3, "@docs": 1, "@py": 1})
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "bogus"),))
        self.assertEqual(
            report.dead_rules, (DeadRule(CodeownersRule(5, "*.rs", ("@rust",)), ()),)
        )

    def test_shadowed_rule_is_dead(self) -> None:
        report = audit_codeowners("src/*.py @a\nsrc/ @b\n", ["src/x.py", "src/y.txt"])
        self.assertEqual(
            report.dead_rules, (DeadRule(CodeownersRule(1, "src/*.py", ("@a",)), (2,)),)
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("*.py @a\nsrc/ @b\n", ["src/x.py", "y.py"])
        self.assertEqual(report.dead_rules, ())

    def test_unowned_files_and_coverage_rounding(self) -> None:
        report = audit_codeowners("lib/ @lib\n", ["lib/a", "b", "c"])
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.owner_file_counts, {"@lib": 1})

    def test_empty_inputs(self) -> None:
        report = audit_codeowners("", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owners, {})
        self.assertEqual(report.owner_file_counts, {})

    def test_deterministic_regardless_of_input_order(self) -> None:
        content = "* @z\n*.md @a\n"
        files = ["b.md", "a.txt", "c/d.md"]
        self.assertEqual(
            audit_codeowners(content, files), audit_codeowners(content, reversed(files))
        )
        self.assertEqual(
            list(audit_codeowners(content, files).owner_file_counts), ["@a", "@z"]
        )


if __name__ == "__main__":
    unittest.main()
