import unittest

from repo_ready.codeowners_audit_d26o7c_021 import (
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
    resolve_rule,
)

SAMPLE = """\
# Default owners
*       @org/core

*.js    @js-dev   # inline comment
/docs/  @docs-team
src/api/ @api-dev
"""


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual([r.line for r in rules], [2, 4, 5, 6])
        self.assertEqual(rules[1].pattern, "*.js")
        self.assertEqual(rules[1].owners, ("@js-dev",))

    def test_pattern_without_owners(self) -> None:
        (rule,) = parse_codeowners("/vendor/\n")
        self.assertEqual(rule.owners, ())

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@bad--name"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestMatching(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        (rule,) = parse_codeowners(f"{pattern} @o")
        return rule.matches(path)

    def test_unanchored_matches_any_depth(self) -> None:
        self.assertTrue(self.match("*.js", "app.js"))
        self.assertTrue(self.match("*.js", "a/b/app.js"))
        self.assertTrue(self.match("build", "x/build/out.txt"))
        self.assertTrue(self.match("docs/", "pkg/docs/readme.md"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(self.match("/build", "build/out.txt"))
        self.assertFalse(self.match("/build", "x/build/out.txt"))
        self.assertTrue(self.match("src/api", "src/api/v1/h.py"))
        self.assertFalse(self.match("src/api", "lib/src/api/h.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(self.match("/docs/", "docs/a/b.md"))
        self.assertFalse(self.match("/docs/", "docs"))
        self.assertFalse(self.match("/docs/", "docsite/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(self.match("docs/*", "docs/a.md"))
        self.assertFalse(self.match("docs/*", "docs/sub/a.md"))
        self.assertTrue(self.match("**/logs", "a/b/logs/x.log"))
        self.assertTrue(self.match("/src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(self.match("file?.txt", "file1.txt"))
        self.assertFalse(self.match("file?.txt", "file10.txt"))
        self.assertFalse(self.match("/a*b", "a/b"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/core",))
        self.assertEqual(resolve_owners(rules, "lib/app.js"), ("@js-dev",))
        self.assertEqual(resolve_owners(rules, "docs/app.js"), ("@docs-team",))
        self.assertEqual(resolve_owners(rules, "src/api/app.js"), ("@api-dev",))

    def test_order_matters(self) -> None:
        rules = parse_codeowners("/docs/ @docs-team\n*.js @js-dev\n")
        self.assertEqual(resolve_owners(rules, "docs/app.js"), ("@js-dev",))
        self.assertEqual(resolve_rule(rules, "docs/app.js").line, 2)

    def test_empty_owner_rule_unsets_ownership(self) -> None:
        rules = parse_codeowners("* @org/core\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertIsNone(resolve_rule([], "a.txt"))


class TestAudit(unittest.TestCase):
    FILES = ["README.md", "lib/app.js", "docs/guide.md", "src/api/h.py", "src/main.py"]

    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("*.js @js-dev\n/docs/ @docs-team\n")
        report = audit_codeowners(rules, self.FILES + ["lib/app.js"])
        self.assertEqual(report.unowned, ("README.md", "src/api/h.py", "src/main.py"))
        self.assertEqual(report.coverage_percent, 40.0)
        self.assertEqual(list(report.owners_by_file), sorted(self.FILES))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        rules = parse_codeowners(SAMPLE.replace("@api-dev", "@api-dev @org/core"))
        report = audit_codeowners(rules, reversed(self.FILES))
        self.assertEqual(
            report.owner_file_counts,
            {"@api-dev": 1, "@docs-team": 1, "@js-dev": 1, "@org/core": 3},
        )
        self.assertEqual(list(report.owner_file_counts), sorted(report.owner_file_counts))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_codeowners(rules, self.FILES), report)

    def test_dead_rules(self) -> None:
        rules = parse_codeowners("/docs/ @a\n*.md @b\n/missing/ @c\n* @d\n")
        report = audit_codeowners(rules, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed"),
                DeadRule(rules[1], "shadowed"),
                DeadRule(rules[2], "no-match"),
            ),
        )

    def test_invalid_owners_are_reported_and_ignored(self) -> None:
        rules = parse_codeowners("* @org/core not-a-handle\n/docs/ bad\n")
        report = audit_codeowners(rules, self.FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "not-a-handle"), InvalidOwner(2, "bad")),
        )
        self.assertEqual(report.unowned, ("docs/guide.md",))
        self.assertEqual(report.owner_file_counts, {"@org/core": 4})
        self.assertEqual(report.coverage_percent, 80.0)

    def test_empty_file_list(self) -> None:
        report = audit_codeowners(parse_codeowners("* @a\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())


if __name__ == "__main__":
    unittest.main()
