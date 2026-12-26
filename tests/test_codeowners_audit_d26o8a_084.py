import unittest

from repo_ready.codeowners_audit_d26o8a_084 import (
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    compile_pattern,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)

SAMPLE = """\
# Default owners
*            @org/core

# Docs and scripts
/docs/       @docs-team @alice   # inline comment
*.js         @frontend
/build/logs/ @ops
\\#notes     @alice
"""


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual([rule.line for rule in rules], [2, 5, 6, 7, 8])
        self.assertEqual(rules[1].pattern, "/docs/")
        self.assertEqual(rules[1].owners, ("@docs-team", "@alice"))

    def test_escaped_hash_is_a_literal_pattern(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(rules[-1].pattern, "#notes")
        self.assertEqual(effective_owners(rules, "#notes"), ("@alice",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def assertMatches(self, pattern: str, path: str, expected: bool) -> None:
        matched = compile_pattern(pattern).match(path) is not None
        self.assertEqual(matched, expected, f"{pattern!r} vs {path!r}")

    def test_anchored_vs_unanchored(self) -> None:
        self.assertMatches("/docs/", "docs/index.md", True)
        self.assertMatches("/docs/", "src/docs/index.md", False)
        self.assertMatches("docs/", "src/docs/index.md", True)
        self.assertMatches("apps/web", "apps/web/main.ts", True)
        self.assertMatches("apps/web", "lib/apps/web/main.ts", False)
        self.assertMatches("README.md", "pkg/README.md", True)

    def test_directory_prefix_matches_descendants(self) -> None:
        self.assertMatches("/build/logs/", "build/logs/a/b.log", True)
        self.assertMatches("/build/logs/", "build/logs", False)
        self.assertMatches("/build/logs", "build/logs", True)

    def test_glob_wildcards(self) -> None:
        self.assertMatches("*.js", "src/app.js", True)
        self.assertMatches("*.js", "src/app.jsx", False)
        self.assertMatches("docs/*", "docs/a.md", True)
        self.assertMatches("docs/*", "docs/sub/a.md", False)
        self.assertMatches("file?.txt", "file1.txt", True)
        self.assertMatches("file?.txt", "file10.txt", False)
        self.assertMatches("**/logs", "deep/nested/logs/x.log", True)
        self.assertMatches("src/**/test_*.py", "src/test_a.py", True)
        self.assertMatches("src/**/test_*.py", "src/a/b/test_a.py", True)
        self.assertMatches("/assets/**", "assets/img/logo.png", True)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(effective_owners(rules, "src/main.py"), ("@org/core",))
        self.assertEqual(effective_owners(rules, "docs/guide.md"), ("@docs-team", "@alice"))
        self.assertEqual(effective_owners(rules, "docs/app.js"), ("@frontend",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("*.js @frontend\n/docs/ @docs-team\n")
        self.assertEqual(effective_owners(rules, "docs/app.js"), ("@docs-team",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        rules = parse_codeowners("* @org/core\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())

    def test_line_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @org/core\n/src/ bob\n")
        self.assertEqual(effective_owners(rules, "src/a.py"), ("@org/core",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @alice\n*.md @bob @alice\n")
        report = audit_codeowners(rules, ["src/a.py", "./README.md", "Makefile", "tools/x.sh"])
        self.assertEqual(report.unowned, ("Makefile", "tools/x.sh"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.owner_file_counts, {"@alice": 2, "@bob": 1})
        self.assertEqual(list(report.owners_by_file), ["Makefile", "README.md", "src/a.py", "tools/x.sh"])

    def test_report_is_deterministic_across_input_order(self) -> None:
        rules = parse_codeowners(SAMPLE)
        files = ["web/app.js", "docs/a.md", "src/x.py", "src/x.py", "build/logs/l.txt"]
        self.assertEqual(audit_codeowners(rules, files), audit_codeowners(rules, reversed(files)))

    def test_coverage_rounding_and_empty_list(self) -> None:
        rules = parse_codeowners("/a/ @alice\n")
        report = audit_codeowners(rules, ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_codeowners(rules, []).coverage_percent, 100.0)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n/legacy/ @old\n*.md @writers\n* @org/core\n")
        report = audit_codeowners(rules, ["docs/a.md", "docs/b.md", "src/x.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "unmatched"),
                DeadRule(rules[2], "shadowed", (4,)),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n*.md @writers\n")
        report = audit_codeowners(rules, ["docs/a.md", "docs/img.png"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_reported(self) -> None:
        rules = parse_codeowners("* @org/core\n/src/ bob @ok @bad/\n")
        report = audit_codeowners(rules, ["src/a.py"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "bob"), InvalidOwner(2, "@bad/")))
        self.assertEqual(report.owners_by_file, {"src/a.py": ("@org/core",)})


if __name__ == "__main__":
    unittest.main()
