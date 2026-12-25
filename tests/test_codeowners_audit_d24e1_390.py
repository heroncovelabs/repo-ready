import unittest

from repo_ready.codeowners_audit_d24e1_390 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_owners,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header comment\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        )
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (4, "\\#notes", ("@docs",)),
        ])


class TestEffectiveOwners(unittest.TestCase):
    def owners(self, content: str, paths: list[str]) -> dict[str, tuple[str, ...]]:
        return effective_owners(parse_codeowners(content), paths)

    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(
            self.owners(content, ["README.md", "tools/x.py", "src/a.py"]),
            {"README.md": ("@all",), "src/a.py": ("@src",), "tools/x.py": ("@py",)},
        )

    def test_order_reversed_changes_winner(self) -> None:
        content = "src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(self.owners(content, ["src/a.py"]), {"src/a.py": ("@all",)})

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        content = "/build/ @root-build\n"
        self.assertEqual(
            self.owners(content, ["build/out.txt", "pkg/build/out.txt"]),
            {"build/out.txt": ("@root-build",), "pkg/build/out.txt": ()},
        )

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\nMakefile @make\n"
        self.assertEqual(
            self.owners(content, ["build/a", "pkg/build/a", "pkg/Makefile"]),
            {"build/a": ("@build",), "pkg/Makefile": ("@make",), "pkg/build/a": ("@build",)},
        )

    def test_directory_prefix_and_glob_wildcards(self) -> None:
        content = "docs/* @docs\napps/**/test_?.py @qa\n"
        self.assertEqual(
            self.owners(content, ["docs/a.md", "docs/deep/b.md", "apps/x/y/test_1.py"]),
            {"apps/x/y/test_1.py": ("@qa",), "docs/a.md": ("@docs",), "docs/deep/b.md": ()},
        )

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @all\n*.py not-a-handle\n"
        self.assertEqual(self.owners(content, ["a.py"]), {"a.py": ("@all",)})


class TestAuditOwnership(unittest.TestCase):
    def test_reports_unowned_files_and_coverage(self) -> None:
        content = "/src/ @dev\n/docs/ \n"
        report = audit_ownership(content, ["src/a.py", "docs/x.md", "setup.cfg", "src/a.py"])
        self.assertEqual(report.unowned, ("docs/x.md", "setup.cfg"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @py\n/legacy/ @old\n* @all\n"
        report = audit_ownership(content, ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, (
            DeadRule(1, "*.py", "shadowed", (3,)),
            DeadRule(2, "/legacy/", "unmatched"),
        ))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_ownership("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_detects_invalid_owner_handles(self) -> None:
        content = "* @ok @org/team dev@example.com bad @-nope\n"
        report = audit_ownership(content, ["a"])
        self.assertEqual(report.invalid_owners, (
            InvalidOwner(1, "*", "bad"),
            InvalidOwner(1, "*", "@-nope"),
        ))
        self.assertEqual(report.unowned, ("a",))

    def test_owner_file_counts_are_deterministic(self) -> None:
        content = "* @b\n*.py @a @c\n"
        report = audit_ownership(content, ["z.py", "y.py", "x.md", "w.md"])
        self.assertEqual(report.owner_file_counts, (("@a", 2), ("@b", 2), ("@c", 2)))
        self.assertEqual(list(report.owners), ["w.md", "x.md", "y.py", "z.py"])
        self.assertEqual(report.coverage_percent, 100.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
