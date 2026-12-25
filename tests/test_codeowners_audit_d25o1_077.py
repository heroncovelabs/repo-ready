import unittest

from repo_ready.codeowners_audit_d25o1_077 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def _matches(pattern: str, path: str) -> bool:
    return OwnerRule(1, pattern, ("@owner",)).matches(path)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team # trailing comment\n\\#notes @scribe\ndocs/\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@scribe",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("*.js", "app.js"))
        self.assertTrue(_matches("*.js", "src/lib/app.js"))
        self.assertTrue(_matches("build", "pkg/build/out.txt"))
        self.assertFalse(_matches("*.js", "app.jsx"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(_matches("/build", "build/out.txt"))
        self.assertFalse(_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(_matches("src/app", "src/app/main.py"))
        self.assertFalse(_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(_matches("docs/", "docs/a.md"))
        self.assertTrue(_matches("docs/", "x/docs/deep/a.md"))
        self.assertFalse(_matches("docs/", "docs"))
        self.assertFalse(_matches("docs/", "docsite/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/a.md"))
        self.assertFalse(_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(_matches("logs/**", "logs/a/b.log"))
        self.assertTrue(_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(_matches("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file10.txt"))
        self.assertTrue(_matches("*", "any/where/file"))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @everyone\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@everyone",))


class AuditTests(unittest.TestCase):
    FILES = ["README.md", "src/app.py", "src/util.py", "docs/guide.md", "scripts/run.sh"]

    def test_unowned_paths_and_coverage(self) -> None:
        report = audit_codeowners("*.py @py\n/docs/ @docs dev@example.com\n", self.FILES)
        self.assertEqual(report.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(report.assignments["src/app.py"], ("@py",))
        self.assertEqual(report.owner_counts, {"@docs": 1, "@py": 2, "dev@example.com": 1})
        self.assertEqual(list(report.assignments), sorted(self.FILES))
        self.assertEqual(report.coverage_percent, 60.0)

    def test_dead_rules(self) -> None:
        content = "*.py @old\n*.go @gophers\nsrc/ @src\n* @everyone\n/src/app.py @app\n"
        report = audit_codeowners(content, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(OwnerRule(1, "*.py", ("@old",)), "shadowed", (4, 5)),
                DeadRule(OwnerRule(2, "*.go", ("@gophers",)), "unmatched"),
                DeadRule(OwnerRule(3, "src/", ("@src",)), "shadowed", (4, 5)),
            ),
        )
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners("* @ok bad-handle\n*.md @-nope\n", self.FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "bad-handle"), InvalidOwner(2, "*.md", "@-nope")),
        )
        self.assertEqual(report.unowned, tuple(sorted(self.FILES)))
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.coverage_percent, 0.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b @a\n"
        first = audit_codeowners(content, self.FILES)
        second = audit_codeowners(content, list(reversed(self.FILES)) + ["README.md"])
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, {"@a": 5, "@b": 2})

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(OwnerRule(1, "*", ("@a",)), "unmatched"),))


if __name__ == "__main__":
    unittest.main()
