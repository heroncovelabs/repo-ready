import unittest

from repo_ready.codeowners_audit_d25o2_009 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py",))],
        )

    def test_directory_prefix_owns_nested_files(self) -> None:
        owners = owners_of("docs/ @docs\n", "docs/a.md", "docs/deep/b.md", "src/docs.py")
        self.assertEqual(owners["docs/a.md"], ("@docs",))
        self.assertEqual(owners["docs/deep/b.md"], ("@docs",))
        self.assertEqual(owners["src/docs.py"], ())

    def test_glob_wildcards(self) -> None:
        owners = owners_of(
            "*.js @js\n/src/**/test_?.py @qa\n",
            "web/app.js",
            "src/a/b/test_x.py",
            "src/a/b/test_xy.py",
        )
        self.assertEqual(owners["web/app.js"], ("@js",))
        self.assertEqual(owners["src/a/b/test_x.py"], ("@qa",))
        self.assertEqual(owners["src/a/b/test_xy.py"], ())


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        owners = owners_of(content, "README.md", "src/app.py", "src/legacy/old.py")
        self.assertEqual(owners["README.md"], ("@default",))
        self.assertEqual(owners["src/app.py"], ("@py",))
        self.assertEqual(owners["src/legacy/old.py"], ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @default\n"
        owners = owners_of(content, "src/legacy/old.py")
        self.assertEqual(owners["src/legacy/old.py"], ("@default",))

    def test_later_rule_without_owners_unowns_path(self) -> None:
        owners = owners_of("* @default\n/vendor/\n", "vendor/lib.c")
        self.assertEqual(owners["vendor/lib.c"], ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        owners = owners_of("build/ @ci\n", "build/out.o", "pkg/build/out.o")
        self.assertEqual(owners["build/out.o"], ("@ci",))
        self.assertEqual(owners["pkg/build/out.o"], ("@ci",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        owners = owners_of("/build/ @ci\n", "build/out.o", "pkg/build/out.o")
        self.assertEqual(owners["build/out.o"], ("@ci",))
        self.assertEqual(owners["pkg/build/out.o"], ())

    def test_inner_slash_anchors_pattern(self) -> None:
        owners = owners_of("src/*.py @py\n", "src/a.py", "lib/src/a.py")
        self.assertEqual(owners["src/a.py"], ("@py",))
        self.assertEqual(owners["lib/src/a.py"], ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n", ["b.py", "a.py", "README.md", "a.py"])
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(list(report.owners), ["README.md", "a.py", "b.py"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @src\n/docs/ @docs\n* @default\n"
        report = audit_coverage(content, ["src/a.py", "tool.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (4,)),
                DeadRule(2, "/src/", "shadowed", (4,)),
                DeadRule(3, "/docs/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @default\n*.py @py\n", ["a.py", "a.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported_and_rule_ignored(self) -> None:
        content = "* @default\n*.py @ok bad-handle @-nope\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.py", "bad-handle"), InvalidOwner(2, "*.py", "@-nope")),
        )
        self.assertEqual(report.owners["a.py"], ("@default",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @py @org/core\n/docs/ @org/core\n"
        paths = ["docs/x.md", "a.py", "b.py", "c.txt", "d.txt"]
        report = audit_coverage(content, paths)
        self.assertEqual(
            report.owner_counts,
            (("@org/core", 3), ("@py", 2), ("@zed", 2)),
        )
        self.assertEqual(audit_coverage(content, reversed(paths)), report)


if __name__ == "__main__":
    unittest.main()
