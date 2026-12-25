import unittest

from repo_ready.codeowners_audit_d25o1_040 import (
    CodeownersRule,
    InvalidOwner,
    audit_ownership,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n/docs/ @docs  # trailing\n*.py @py\n")
        self.assertEqual(
            rules,
            (CodeownersRule(3, "/docs/", ("@docs",)), CodeownersRule(4, "*.py", ("@py",))),
        )


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversed_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@default",))

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        content = "/build/ @root-build\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@root-build",))
        self.assertEqual(owners_of(content, "pkg/build/out.txt"), ())

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @any-build\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@any-build",))
        self.assertEqual(owners_of(content, "pkg/build/out.txt"), ("@any-build",))

    def test_glob_wildcards(self) -> None:
        content = "docs/*.md @docs\nsrc/**/test_?.py @qa\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/guide.md"), ())
        self.assertEqual(owners_of(content, "src/a/b/test_x.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_xy.py"), ())


class TestAuditOwnership(unittest.TestCase):
    def test_effective_owners_and_unowned_files(self) -> None:
        report = audit_ownership("*.py @py\n/docs/ @docs\n", ["b.py", "docs/a.md", "c.txt"])
        self.assertEqual(
            report.effective_owners,
            (("b.py", ("@py",)), ("c.txt", ()), ("docs/a.md", ("@docs",))),
        )
        self.assertEqual(report.unowned, ("c.txt",))
        self.assertFalse(report.ok)

    def test_owner_less_rule_unowns_matching_files(self) -> None:
        report = audit_ownership("* @default\n/vendor/\n", ["vendor/lib.c", "main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))

    def test_shadowed_rule_is_dead(self) -> None:
        content = "* @default\n/src/*.py @old\n/src/ @new\n"
        report = audit_ownership(content, ["src/app.py", "README.md"])
        self.assertEqual(report.dead_rules, (CodeownersRule(2, "/src/*.py", ("@old",)),))

    def test_rule_that_still_wins_somewhere_is_not_dead(self) -> None:
        report = audit_ownership("* @default\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported_and_ignored(self) -> None:
        content = "* @default\n*.py @py not-a-handle @bad--name\n"
        report = audit_ownership(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.py", "not-a-handle"), InvalidOwner(2, "*.py", "@bad--name")),
        )
        self.assertEqual(report.effective_owners, (("a.py", ("@default",)),))

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        content = "*.py @py @org/core\n*.md @docs @org/core\n"
        paths = ["z.md", "a.py", "b.py", "a.py", "c.txt"]
        report = audit_ownership(content, paths)
        self.assertEqual(
            report.owner_counts,
            (("@org/core", 3), ("@py", 2), ("@docs", 1)),
        )
        self.assertEqual(report.coverage_percent, 75.0)
        self.assertEqual(audit_ownership(content, reversed(paths)), report)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_ownership("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        empty = audit_ownership("*.py @py\n", [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertTrue(empty.ok)


if __name__ == "__main__":
    unittest.main()
