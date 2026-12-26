import unittest

from repo_ready.codeowners import CodeownersRule, parse_codeowners
from repo_ready.codeowners_audit_d26o8b_084 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        report = audit_coverage(
            "# owners\n\n*.py @py  # python files\n", ["a.py"]
        )
        self.assertEqual(report.rules, (CodeownersRule(3, "*.py", ("@py",)),))
        self.assertEqual(report.owners, (("a.py", ("@py",)),))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_reordering_changes_the_winner(self) -> None:
        content = "src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@all",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @all\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@all",))

    def test_rule_without_owners_unowns_matching_files(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @ci\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@ci",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@ci",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @ci\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@ci",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @docs\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @top\nsrc/**/test_?.py @qa\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@top",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())
        self.assertEqual(owners_of(content, "src/x/y/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "src/ @dev\n", ["src/a.py", "README.md", "setup.cfg", "src/a.py"]
        )
        self.assertEqual(report.unowned, ("README.md", "setup.cfg"))
        self.assertEqual(report.total, 3)
        self.assertEqual(report.owned, 1)
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        content = "*.py @py\n/docs/ @docs\n* @all\n"
        report = audit_coverage(content, ["a.py", "lib/b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(CodeownersRule(1, "*.py", ("@py",)), "shadowed", (3,)),
                DeadRule(CodeownersRule(2, "/docs/", ("@docs",)), "no-match"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @src\n", ["a.py", "src/b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok @bad_handle dev@example.com\n*.md docs-team @org/docs\n"
        report = audit_coverage(content, ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "@bad_handle"), InvalidOwner(2, "docs-team")),
        )
        self.assertEqual(report.unowned, ("a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b\n*.py @a @c\n"
        files = ["z.py", "x.md", "y.py", "w.txt"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, (("@a", 2), ("@b", 2), ("@c", 2)))
        self.assertEqual(report, audit_coverage(content, reversed(files)))
        self.assertEqual(
            [path for path, _ in report.owners], ["w.txt", "x.md", "y.py", "z.py"]
        )


if __name__ == "__main__":
    unittest.main()
