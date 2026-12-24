import unittest

from repo_ready.codeowners_audit_d24a6_290 import (
    InvalidOwner,
    audit_ownership,
    compile_pattern,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)

CODEOWNERS = """\
# Default owners
*           @org/core
docs/       @docs-team   # inline comment
*.py        @py-dev
/src/legacy/ @legacy
src/generated/
"""


def _matches(pattern: str, path: str) -> bool:
    return bool(compile_pattern(pattern).match(path))


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual([r.line for r in rules], [2, 3, 4, 5, 6])
        self.assertEqual(rules[1].pattern, "docs/")
        self.assertEqual(rules[1].owners, ("@docs-team",))
        self.assertEqual(rules[4].owners, ())

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class PatternTests(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("build", "build/out.txt"))
        self.assertTrue(_matches("build", "pkg/build/out.txt"))
        self.assertTrue(_matches("*.py", "a/b/c.py"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(_matches("/build", "build/out.txt"))
        self.assertFalse(_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(_matches("src/app", "src/app/main.py"))
        self.assertFalse(_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertTrue(_matches("docs/", "docs/a/b.md"))
        self.assertTrue(_matches("docs/", "pkg/docs/b.md"))
        self.assertFalse(_matches("docs/", "docs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/a.md"))
        self.assertFalse(_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(_matches("docs/**/*.md", "docs/a/b/c.md"))
        self.assertTrue(_matches("docs/**/*.md", "docs/c.md"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file12.txt"))
        self.assertTrue(_matches("**/logs", "a/b/logs/x.log"))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual(effective_owners(rules, "README.md"), ("@org/core",))
        self.assertEqual(effective_owners(rules, "docs/conf.py"), ("@py-dev",))
        self.assertEqual(effective_owners(rules, "docs/index.md"), ("@docs-team",))
        self.assertEqual(effective_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("*.py @py-dev\ndocs/ @docs-team\n")
        self.assertEqual(effective_owners(rules, "docs/conf.py"), ("@docs-team",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual(effective_owners(rules, "src/generated/api.py"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @core\n*.py @ok not_a_handle\n")
        self.assertEqual(effective_owners(rules, "a.py"), ("@core",))


class AuditTests(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @dev\n")
        report = audit_ownership(rules, ["src/a.py", "./README.md", "scripts/run.sh", "src/b.py"])
        self.assertEqual(report.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(report.owner_file_counts, {"@dev": 2})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules(self) -> None:
        text = "*.md @docs\nREADME.md @readme\n*.md @all-docs\n*.rs @rust\n"
        report = audit_ownership(parse_codeowners(text), ["README.md", "guide.md"])
        self.assertEqual([r.line for r in report.shadowed_rules], [1, 2])
        self.assertEqual([r.line for r in report.unmatched_rules], [4])
        self.assertEqual([r.line for r in report.dead_rules], [1, 2, 4])
        self.assertEqual(report.owner_file_counts, {"@all-docs": 2})

    def test_invalid_owners_reported(self) -> None:
        report = audit_ownership(parse_codeowners("* @ok bad-handle\n"), ["a.txt"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(1, "bad-handle"),))
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.dead_rules, ())

    def test_counts_are_deterministic(self) -> None:
        rules = parse_codeowners("* @zed @amy\n*.py @amy\n")
        files = ["b.py", "a.txt", "c.py"]
        first = audit_ownership(rules, files)
        second = audit_ownership(rules, list(reversed(files)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owner_file_counts.items()), [("@amy", 3), ("@zed", 1)])
        self.assertEqual(list(first.owners_by_file), ["a.txt", "b.py", "c.py"])
        self.assertEqual(first.coverage_percent, 100.0)

    def test_coverage_rounding_and_empty(self) -> None:
        rules = parse_codeowners("a.txt @x\n")
        report = audit_ownership(rules, ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_ownership(rules, []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
