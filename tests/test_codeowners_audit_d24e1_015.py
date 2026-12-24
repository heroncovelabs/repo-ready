import unittest

from repo_ready.codeowners_audit_d24e1_015 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_rules,
)


class ParseRulesTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# leading comment\n"
            "\n"
            "*.py @py-team  # trailing comment @ignored\n"
            "\\#notes.md @doc\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.md", ("@doc",)),
            ),
        )
        self.assertTrue(rules[1].matches("#notes.md"))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "nobody@"):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchingTests(unittest.TestCase):
    def owners(self, content: str, path: str) -> tuple[str, ...]:
        return effective_owners(parse_rules(content), path)

    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/ @src\n"
        self.assertEqual(self.owners(content, "README.md"), ("@everyone",))
        self.assertEqual(self.owners(content, "tool.py"), ("@py",))
        self.assertEqual(self.owners(content, "src/app.py"), ("@src",))
        reordered = "src/ @src\n*.py @py\n* @everyone\n"
        self.assertEqual(self.owners(reordered, "src/app.py"), ("@everyone",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertEqual(self.owners("/build @b\n", "build/out.txt"), ("@b",))
        self.assertEqual(self.owners("/build @b\n", "pkg/build/out.txt"), ())
        self.assertEqual(self.owners("build/ @b\n", "pkg/build/out.txt"), ("@b",))
        self.assertEqual(self.owners("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(self.owners("docs/api @d\n", "src/docs/api/x.md"), ())

    def test_directory_prefix_and_globs(self) -> None:
        self.assertEqual(self.owners("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(self.owners("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(self.owners("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(self.owners("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(self.owners("file?.txt @f\n", "dir/file1.txt"), ("@f",))
        self.assertEqual(self.owners("*.md @m\n", "dir/sub/readme.md"), ("@m",))
        self.assertEqual(self.owners("*.md @m\n", "readme.mdx"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py not-a-handle\n"
        self.assertEqual(self.owners(content, "a.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(self.owners("* @everyone\nvendor/\n", "vendor/lib.c"), ())


class AuditCoverageTests(unittest.TestCase):
    CONTENT = (
        "# global fallback\n"
        "* @old\n"
        "*.py @py @lead\n"
        "/docs/ @docs\n"
        "*.rb @ruby\n"
        "/ci/ bad_handle\n"
        "**/*.js @web\n"
        "src/ @lead\n"
    )
    FILES = ["src/app.py", "tool.py", "docs/guide.md", "docs/conf.py", "ci/run.sh", "README"]

    def test_unowned_and_assignments(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.assignments,
            {
                "README": ("@old",),
                "ci/run.sh": ("@old",),
                "docs/conf.py": ("@docs",),
                "docs/guide.md": ("@docs",),
                "src/app.py": ("@lead",),
                "tool.py": ("@py", "@lead"),
            },
        )
        self.assertEqual(report.unowned, ())

        report = audit_coverage("*.py @py\nlegacy/\n", ["a.py", "legacy/b.py", "c.txt"])
        self.assertEqual(report.unowned, ("c.txt", "legacy/b.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_dead_rules(self) -> None:
        content = "*.py @py\nsrc/ @src\n*.rb @ruby\n"
        report = audit_coverage(content, ["src/a.py", "src/b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(OwnerRule(1, "*.py", ("@py",)), (2,)),
                DeadRule(OwnerRule(3, "*.rb", ("@ruby",)), ()),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "/ci/", "bad_handle"),))
        self.assertNotIn(6, [dead.rule.line for dead in report.dead_rules])

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        first = audit_coverage(self.CONTENT, self.FILES)
        second = audit_coverage(self.CONTENT, list(reversed(self.FILES)) + ["tool.py"])
        self.assertEqual(first, second)
        self.assertEqual(
            list(first.owner_counts.items()),
            [("@docs", 2), ("@lead", 2), ("@old", 2), ("@py", 1)],
        )
        self.assertEqual(first.coverage_percent, 100.0)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
