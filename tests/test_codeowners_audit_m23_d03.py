import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)

CODEOWNERS = """\
# Default owners
*               @org/core

*.js            @web-dev   # inline comment
/docs/          @docs-team
docs/*.md       @writers
build/logs/     @ops
legacy/         @old-team
legacy/         @maintainers
/apps/          bad_owner
"""

FILES = [
    "README.md",
    "src/app.js",
    "docs/index.md",
    "docs/api/ref.md",
    "legacy/old.py",
    "apps/main.py",
]


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual(rules[0], OwnerRule(2, "*", ("@org/core",)))
        self.assertEqual(rules[1], OwnerRule(4, "*.js", ("@web-dev",)))
        self.assertEqual(len(rules), 8)

    def test_escaped_hash_pattern(self) -> None:
        (rule,) = parse_codeowners("\\#notes.txt @a\n")
        self.assertTrue(rule.matches("#notes.txt"))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-a"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestMatching(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        return OwnerRule(1, pattern, ("@a",)).matches(path)

    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(self.match("logs/", "logs/a.txt"))
        self.assertTrue(self.match("logs/", "app/logs/a.txt"))
        self.assertTrue(self.match("*.py", "deep/nested/x.py"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(self.match("/logs/", "logs/a.txt"))
        self.assertFalse(self.match("/logs/", "app/logs/a.txt"))
        self.assertTrue(self.match("build/logs/", "build/logs/x/y.log"))
        self.assertFalse(self.match("build/logs/", "src/build/logs/y.log"))

    def test_directory_prefix_without_trailing_slash(self) -> None:
        self.assertTrue(self.match("/src", "src/pkg/mod.py"))
        self.assertFalse(self.match("/src", "srcs/mod.py"))

    def test_trailing_slash_does_not_match_file(self) -> None:
        self.assertFalse(self.match("logs/", "logs"))

    def test_single_star_stays_in_directory(self) -> None:
        self.assertTrue(self.match("docs/*", "docs/a.md"))
        self.assertFalse(self.match("docs/*", "docs/sub/a.md"))
        self.assertTrue(self.match("a/?.txt", "a/b.txt"))
        self.assertFalse(self.match("a/?.txt", "a/bc.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(self.match("**/logs", "x/y/logs/z.log"))
        self.assertTrue(self.match("docs/**", "docs/a/b/c.md"))
        self.assertTrue(self.match("a/**/b.txt", "a/b.txt"))
        self.assertTrue(self.match("a/**/b.txt", "a/x/y/b.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.js @js\n/src/ @src\n")
        self.assertEqual(effective_owners(rules, "src/app.js"), ("@src",))
        self.assertEqual(effective_owners(rules, "lib/app.js"), ("@js",))
        self.assertEqual(effective_owners(rules, "README.md"), ("@all",))

    def test_order_reversed_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.js @js\n")
        self.assertEqual(effective_owners(rules, "src/app.js"), ("@js",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n/apps/ bad_owner\n")
        self.assertEqual(effective_owners(rules, "apps/main.py"), ("@all",))


class TestAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.report = audit_coverage(CODEOWNERS, FILES)

    def test_effective_owners(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@org/core",),
                "apps/main.py": ("@org/core",),
                "docs/api/ref.md": ("@docs-team",),
                "docs/index.md": ("@writers",),
                "legacy/old.py": ("@maintainers",),
                "src/app.js": ("@web-dev",),
            },
        )

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(by_line[7], "no-match"),
                DeadRule(by_line[8], "shadowed", (9,)),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(10, "bad_owner"),))

    def test_owner_counts_and_full_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [
                ("@docs-team", 1),
                ("@maintainers", 1),
                ("@org/core", 2),
                ("@web-dev", 1),
                ("@writers", 1),
            ],
        )
        self.assertEqual(self.report.unowned, ())
        self.assertEqual(self.report.coverage_percent, 100.0)

    def test_unowned_files_and_partial_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @dev\n/src/vendor/\n",
            ["src/a.py", "src/vendor/x.c", "README.md", "src/a.py"],
        )
        self.assertEqual(report.unowned, ("README.md", "src/vendor/x.c"))
        self.assertEqual(report.owner_file_counts, {"@dev": 1})
        self.assertEqual(report.coverage_percent, 33.33)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(CODEOWNERS, reversed(FILES)), self.report)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(parse_codeowners("* @a\n")[0], "no-match"),))


if __name__ == "__main__":
    unittest.main()
