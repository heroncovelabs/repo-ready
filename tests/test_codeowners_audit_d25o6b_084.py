import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d25o6b_084 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestEffectiveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "src/ @src\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))

    def test_comments_are_ignored(self) -> None:
        content = "# owners\n*.md @docs  # markdown\n"
        self.assertEqual(owners_of(content, "a/b.md"), ("@docs",))

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        content = "/build/ @infra\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@infra",))
        self.assertEqual(owners_of(content, "pkg/build/out.txt"), ())

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @infra\nlogs @ops\n"
        self.assertEqual(owners_of(content, "pkg/build/out.txt"), ("@infra",))
        self.assertEqual(owners_of(content, "a/b/logs/x.log"), ("@ops",))

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\ndocs/**/*.png @design\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())
        self.assertEqual(owners_of(content, "docs/guide/img/a.png"), ("@design",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @ok\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@ok",))


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("src/ @src\n", ["src/a.py", "README.md", "setup.py"])
        self.assertEqual(report.unowned, ("README.md", "setup.py"))
        self.assertEqual(report.owners["src/a.py"], ("@src",))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_rule_without_owners_makes_files_unowned(self) -> None:
        report = audit_coverage("* @all\n/vendor/\n", ["a.py", "vendor/lib.py"])
        self.assertEqual(report.unowned, ("vendor/lib.py",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @py\n* @all\n/missing/ @ghost\nsrc/ @src\n"
        report = audit_coverage(content, ["src/a.py", "b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (2, 4)),
                DeadRule(3, "/missing/", "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok @-bad dev@example.com\n*.md docs\n"
        report = audit_coverage(content, ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "@-bad"), InvalidOwner(2, "*.md", "docs")),
        )
        self.assertEqual(report.unowned, ("a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b\n*.py @a @c\n"
        files = ["z.py", "y.txt", "x.py", "./x.py", "w.txt"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, (("@a", 2), ("@b", 2), ("@c", 2)))
        self.assertEqual(list(report.owners), ["w.txt", "x.py", "y.txt", "z.py"])
        self.assertEqual(audit_coverage(content, reversed(files)), report)
        self.assertEqual(report.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
