import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d25o1_001 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return audit_coverage(content, [path]).owners[path]


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversed_changes_winner(self) -> None:
        content = "src/ @src\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@default",))

    def test_comments_are_ignored(self) -> None:
        content = "# owners\n\n*.md @docs  # trailing\n"
        self.assertEqual(owners_of(content, "a/b.md"), ("@docs",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @good\n*.py @bad!\n")
        self.assertEqual(effective_rule(rules, "x.py"), rules[0])

    def test_empty_owner_rule_unowns_path(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(owners_of(content, "pkg/docs/a.md"), ("@docs",))
        content = "build @build\n"
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))

    def test_anchored_matches_only_at_root(self) -> None:
        content = "/build @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/*.md @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/a.md"), ())
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "/src/**/test_*.py @qa\n"
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_a.py"), ("@qa",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n", ["b.txt", "a.py", "c.md", "a.py"])
        self.assertEqual(report.unowned, ("b.txt", "c.md"))
        self.assertEqual(list(report.owners), ["a.py", "b.txt", "c.md"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_coverage_with_no_files(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/legacy/ @old\n* @default\n"
        report = audit_coverage(content, ["a.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3,)),
                DeadRule(2, "/legacy/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @default\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok user@example.com @-bad\ndocs/ @org/team not-a-handle\n"
        report = audit_coverage(content, ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(1, "*", "@-bad"),
                InvalidOwner(2, "docs/", "not-a-handle"),
            ),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @py @a\n"
        files = ["z.py", "x.md", "y.py", "w.txt"]
        report = audit_coverage(content, files)
        expected = (("@a", 4), ("@b", 2), ("@py", 2))
        self.assertEqual(report.owner_counts, expected)
        self.assertEqual(audit_coverage(content, reversed(files)), report)


if __name__ == "__main__":
    unittest.main()
