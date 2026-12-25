import unittest

from repo_ready.codeowners_audit_d25o5_057 import (
    InvalidOwner,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header comment\n"
            "\n"
            "*.py @py-team  # inline comment\n"
            "\\#notes.txt @scribe\n"
        )
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py-team",)),
            (4, "#notes.txt", ("@scribe",)),
        ])

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@alice"))
        self.assertTrue(is_valid_owner("@acme/web-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("alice"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@acme/"))


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.js @js\ndocs/ @docs\n")
        self.assertEqual(resolve_owners(rules, "src/app.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "docs/app.js"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        rules = parse_codeowners("docs/ @docs\n* @default\n")
        self.assertEqual(resolve_owners(rules, "docs/guide.md"), ("@default",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/build/ @root-build\nlogs/ @any-logs\n")
        self.assertEqual(resolve_owners(rules, "build/out.o"), ("@root-build",))
        self.assertEqual(resolve_owners(rules, "pkg/build/out.o"), ())
        self.assertEqual(resolve_owners(rules, "logs/a.log"), ("@any-logs",))
        self.assertEqual(resolve_owners(rules, "pkg/deep/logs/a.log"), ("@any-logs",))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        rules = parse_codeowners("src/api @api\n")
        self.assertEqual(resolve_owners(rules, "src/api/v1.py"), ("@api",))
        self.assertEqual(resolve_owners(rules, "lib/src/api/v1.py"), ())

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("docs/* @docs\n**/tests/** @qa\nfile?.txt @q\n")
        self.assertEqual(resolve_owners(rules, "docs/index.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "docs/sub/page.md"), ())
        self.assertEqual(resolve_owners(rules, "a/b/tests/c/d.py"), ("@qa",))
        self.assertEqual(resolve_owners(rules, "x/file1.txt"), ("@q",))
        self.assertEqual(resolve_owners(rules, "x/file12.txt"), ())

    def test_star_does_not_cross_directories(self) -> None:
        rules = parse_codeowners("/src/*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/main.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/pkg/main.py"), ())

    def test_rule_without_owners_unsets_ownership(self) -> None:
        rules = parse_codeowners("* @default\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_codeowners(
            "*.md @docs\n"           # line 1: shadowed by line 3 for every .md file
            "/src/ @core bad-handle\n"
            "*.md @writers\n"
            "/legacy/ @ghost\n"      # line 4: matches nothing
        )
        self.files = ["src/a.py", "src/b.py", "README.md", "scripts/run.sh", "./src/c.md"]

    def test_unowned_files(self) -> None:
        report = audit_coverage(self.rules, self.files)
        self.assertEqual(report.unowned, ("scripts/run.sh",))
        self.assertEqual(report.owners_by_file["src/c.md"], ("@writers",))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.rules, self.files)
        dead = [(d.rule.line, d.reason) for d in report.dead_rules]
        self.assertEqual(dead, [(1, "shadowed"), (4, "no-match")])

    def test_invalid_owners_reported_and_ignored(self) -> None:
        report = audit_coverage(self.rules, self.files)
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "bad-handle"),))
        self.assertEqual(report.owners_by_file["src/a.py"], ("@core",))

    def test_rule_with_only_invalid_owners_leaves_file_unowned(self) -> None:
        report = audit_coverage(parse_codeowners("* nobody\n"), ["a.txt"])
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_coverage(self.rules, self.files)
        again = audit_coverage(self.rules, list(reversed(self.files)))
        self.assertEqual(report.owner_file_counts, {"@core": 2, "@writers": 2})
        self.assertEqual(list(report.owner_file_counts), ["@core", "@writers"])
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(report.to_dict(), again.to_dict())

    def test_empty_file_list(self) -> None:
        report = audit_coverage(self.rules, [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
