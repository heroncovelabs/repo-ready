import unittest

from repo_ready.codeowners_audit_d25o6b_133 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\ndocs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs",)),
            ),
        )


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/tests/** @qa\nlog?.txt @ops\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())
        self.assertEqual(owners_of(content, "a/b/tests/c/d.py"), ("@qa",))
        self.assertEqual(owners_of(content, "log1.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "log10.txt"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n", ["b.py", "a.py", "README.md", "a.py"])
        self.assertEqual(report.owners, {"README.md": (), "a.py": ("@py",), "b.py": ("@py",)})
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n*.rs @rust\n* @all\n"
        report = audit_coverage(content, ["a.py", "b.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3,)),
                DeadRule(2, "*.rs", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_rule_is_reported_and_ignored(self) -> None:
        content = "* @all\n*.py @py not-a-handle\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "*.py", "not-a-handle"),))
        self.assertEqual(report.owners, {"a.py": ("@all",)})
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b\n*.py @a @b\ndocs/ @c\n"
        files = ["x.py", "y.py", "z.md", "docs/q.md"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, (("@b", 3), ("@a", 2), ("@c", 1)))
        self.assertEqual(audit_coverage(content, reversed(files)), report)


if __name__ == "__main__":
    unittest.main()
