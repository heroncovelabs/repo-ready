import unittest

from repo_ready.codeowners_audit_d25o4_145 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (Rule(3, "*.py", ("@py",)), Rule(4, "\\#notes", ("@docs",))),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (Rule(1, "vendor/", ()),))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("docs", "docs/a.md"))
        self.assertTrue(pattern_matches("docs", "pkg/docs/a.md"))
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/docs", "docs/a.md"))
        self.assertFalse(pattern_matches("/docs", "pkg/docs/a.md"))
        self.assertTrue(pattern_matches("src/api", "src/api/v1/x.py"))
        self.assertFalse(pattern_matches("src/api", "lib/src/api/x.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/out/a.o"))
        self.assertFalse(pattern_matches("build/", "build"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("*.js", "main.jsx"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversed_changes_winner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n* @all\n", "src/app.py"), ("@all",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\nvendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for token in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "user@"):
            self.assertFalse(is_valid_owner(token), token)


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md", "docs/x.md"])
        self.assertEqual(report.unowned, ("README.md", "docs/x.md"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @src\n/missing/ @ghost\n"
        report = audit_codeowners(content, ["src/a.py", "src/b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(Rule(1, "*.py", ("@py",)), "shadowed", (2,)),
                DeadRule(Rule(3, "/missing/", ("@ghost",)), "no-match"),
            ),
        )

    def test_invalid_owners_reported(self) -> None:
        report = audit_codeowners("* @ok bad-handle @also/\n", ["a.txt"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(1, "@also/")),
        )
        self.assertEqual(report.unowned, ("a.txt",))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @py @alpha\n"
        paths = ["b.py", "./a.py", "README.md", "a.py"]
        report = audit_codeowners(content, paths)
        self.assertEqual(
            list(report.owner_counts.items()), [("@alpha", 2), ("@py", 2), ("@zed", 1)]
        )
        self.assertEqual(list(report.assignments), ["README.md", "a.py", "b.py"])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_codeowners(content, reversed(paths)), report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(Rule(1, "*", ("@all",)), "no-match"),))


if __name__ == "__main__":
    unittest.main()
