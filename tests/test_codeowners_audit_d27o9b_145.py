import unittest

from repo_ready.codeowners_audit_d27o9b_145 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    parse_codeowners,
)


def owners_of(report, path):
    return dict(report.owners)[path]


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# top comment\n\n*.py @py-team  # trailing comment\n   \n/docs/ @docs\n"
        )
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py-team",)),
            (5, "/docs/", ("@docs",)),
        ])


class TestResolution(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        report = audit_ownership("* @everyone\n*.py @py\nsrc/ @src\n", ["src/app.py", "lib/x.py", "README"])
        self.assertEqual(owners_of(report, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(report, "lib/x.py"), ("@py",))
        self.assertEqual(owners_of(report, "README"), ("@everyone",))

    def test_order_reversed_changes_winner(self) -> None:
        report = audit_ownership("src/ @src\n*.py @py\n", ["src/app.py"])
        self.assertEqual(owners_of(report, "src/app.py"), ("@py",))

    def test_anchored_vs_unanchored(self) -> None:
        files = ["build/out.txt", "pkg/build/out.txt"]
        unanchored = audit_ownership("build/ @b\n", files)
        anchored = audit_ownership("/build/ @b\n", files)
        self.assertEqual(unanchored.unowned, ())
        self.assertEqual(anchored.unowned, ("pkg/build/out.txt",))

    def test_inner_slash_anchors_pattern(self) -> None:
        report = audit_ownership("docs/api @d\n", ["docs/api/index.md", "x/docs/api/index.md"])
        self.assertEqual(report.unowned, ("x/docs/api/index.md",))

    def test_glob_wildcards(self) -> None:
        files = ["docs/a.md", "docs/sub/b.md", "src/deep/x/test_y.py", "src/z.py"]
        report = audit_ownership("docs/* @top\n**/test_*.py @qa\n", files)
        self.assertEqual(owners_of(report, "docs/a.md"), ("@top",))
        self.assertEqual(owners_of(report, "src/deep/x/test_y.py"), ("@qa",))
        self.assertEqual(report.unowned, ("docs/sub/b.md", "src/z.py"))

    def test_rule_without_owners_unowns_paths(self) -> None:
        report = audit_ownership("* @all\nvendor/\n", ["vendor/lib.c", "main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("*.py @py\n", ["a.py", "b.md", "c.txt", "d.py"])
        self.assertEqual(report.unowned, ("b.md", "c.txt"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_rounding_and_empty(self) -> None:
        self.assertEqual(audit_ownership("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_ownership("a @x\n", []).coverage_percent, 100.0)

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @py\n*.go @go\n* @all\n"
        report = audit_ownership(content, ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, (
            DeadRule(1, "*.py", "shadowed", (3,)),
            DeadRule(2, "*.go", "unmatched"),
        ))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_ownership("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported_and_ignored(self) -> None:
        report = audit_ownership("* @all\n*.py @good bad-handle @-x\n", ["a.py"])
        self.assertEqual(report.invalid_owners, (
            InvalidOwner(2, "*.py", "bad-handle"),
            InvalidOwner(2, "*.py", "@-x"),
        ))
        self.assertEqual(owners_of(report, "a.py"), ("@all",))

    def test_valid_owner_forms(self) -> None:
        report = audit_ownership("* @user @org/team-a dev@example.com\n", ["a"])
        self.assertEqual(report.invalid_owners, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @py @a\n"
        files = ["z.py", "y.py", "x.md", "w.md", "y.py"]
        report = audit_ownership(content, files)
        self.assertEqual(report.owner_counts, (("@a", 4), ("@b", 2), ("@py", 2)))
        self.assertEqual([path for path, _ in report.owners], ["w.md", "x.md", "y.py", "z.py"])
        self.assertEqual(report, audit_ownership(content, reversed(files)))


if __name__ == "__main__":
    unittest.main()
