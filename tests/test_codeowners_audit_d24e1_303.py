import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d24e1_303 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), [path])[path]


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py-team\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py-team",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py-team\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py-team",))

    def test_comments_and_ownerless_rule(self) -> None:
        content = "# owners\n* @everyone  # default\n/vendor/\n"
        self.assertEqual(owners_of(content, "lib/a.py"), ("@everyone",))
        self.assertEqual(owners_of(content, "vendor/x/y.c"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/docs/index.md"), ("@docs",))
        content = "build @build\n"
        self.assertEqual(owners_of(content, "a/b/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "a/build/out.o"), ())
        content = "src/docs @docs\n"
        self.assertEqual(owners_of(content, "src/docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/src/docs/a.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\napps/**/test_?.py @qa\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())
        self.assertEqual(owners_of(content, "apps/x/y/test_1.py"), ("@qa",))
        self.assertEqual(owners_of(content, "apps/test_12.py"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.md", "./a.py", "c/d.txt"])
        self.assertEqual(report.unowned, ("b.md", "c/d.txt"))
        self.assertEqual(report.total, 3)
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "src/ @old\n/src/ @new\n*.rs @rust\n* @fallback\n/src/** @final\n"
        report = audit_coverage(content, ["src/a.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "src/", (5,)),
                DeadRule(2, "/src/", (5,)),
                DeadRule(3, "*.rs", ()),
            ),
        )
        self.assertTrue(report.dead_rules[0].shadowed)
        self.assertFalse(report.dead_rules[2].shadowed)

    def test_invalid_owner_handles_are_reported_and_ignored(self) -> None:
        content = "* @team\n*.py @ok bad-handle @-nope\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(2, "*.py", "bad-handle"),
                InvalidOwner(2, "*.py", "@-nope"),
            ),
        )
        self.assertEqual(report.owners, (("a.py", ("@team",)),))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.md @docs @a\n"
        paths = ["z.md", "x.py", "y.md"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.owner_counts, (("@a", 3), ("@docs", 2), ("@b", 1)))
        self.assertEqual(report, audit_coverage(content, reversed(paths)))


if __name__ == "__main__":
    unittest.main()
