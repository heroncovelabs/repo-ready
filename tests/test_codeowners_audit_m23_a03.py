import unittest

from repo_ready.codeowners_audit_m23_a03 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_skips_comments_and_keeps_rule_order(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\ndocs/ @org/docs\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py",)), (4, "docs/", ("@org/docs",))],
        )


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "/src/ @src\n* @default\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@default",))

    def test_rule_without_owners_unowns_matching_paths(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/test_?.py @qa\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/deep/a.md"), ())
        self.assertEqual(owners_of(content, "a/b/test_x.py"), ("@qa",))
        self.assertEqual(owners_of(content, "a/b/test_xy.py"), ())


class TestAudit(unittest.TestCase):
    def test_reports_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n", ["b.py", "a.py", "README.md", "a.py"])
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(list(report.owners), ["README.md", "a.py", "b.py"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "/src/ @old\n*.md @docs\n/src/ @new\n/missing/ @ghost\n"
        report = audit_coverage(content, ["src/a.py", "src/b.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "/src/", "shadowed", (3,)),
                DeadRule(4, "/missing/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported_and_ignored(self) -> None:
        content = "* @all\n*.py @py not-a-handle @bad--name\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(2, "*.py", "not-a-handle"),
                InvalidOwner(2, "*.py", "@bad--name"),
            ),
        )
        self.assertEqual(report.owners["a.py"], ("@all",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @all\n*.py @py @all\ndocs/ @docs dev@example.com\n"
        files = ["docs/b.md", "x.py", "docs/a.md", "y.txt", "z.py"]
        report = audit_coverage(content, files)
        self.assertEqual(
            report.owner_counts,
            (("@all", 3), ("@docs", 2), ("@py", 2), ("dev@example.com", 2)),
        )
        self.assertEqual(audit_coverage(content, reversed(files)), report)
        self.assertEqual(report.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
