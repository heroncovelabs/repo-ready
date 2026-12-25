import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d24e1_351 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_owners,
)


def owners_for(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestEffectiveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\nsrc/ @src\n"
        self.assertEqual(
            owners_for(content, "README.md", "tool.py", "src/app.py"),
            {"README.md": ("@default",), "src/app.py": ("@src",), "tool.py": ("@py",)},
        )

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "src/ @src\n* @default\n"
        self.assertEqual(owners_for(content, "src/app.py"), {"src/app.py": ("@default",)})

    def test_comments_are_ignored(self) -> None:
        content = "# owners\n\n*.md @docs # trailing note\n"
        self.assertEqual(owners_for(content, "a/b.md"), {"a/b.md": ("@docs",)})

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @root-build\n"
        self.assertEqual(
            owners_for(content, "build/out.o", "pkg/build/out.o"),
            {"build/out.o": ("@root-build",), "pkg/build/out.o": ()},
        )

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @any-build\n*.lock @locks\n"
        self.assertEqual(
            owners_for(content, "pkg/build/out.o", "deep/dir/poetry.lock"),
            {"deep/dir/poetry.lock": ("@locks",), "pkg/build/out.o": ("@any-build",)},
        )

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\nsrc/**/test_?.py @qa\n"
        self.assertEqual(
            owners_for(content, "docs/a.md", "docs/sub/b.md", "src/x/y/test_1.py"),
            {
                "docs/a.md": ("@docs",),
                "docs/sub/b.md": (),
                "src/x/y/test_1.py": ("@qa",),
            },
        )

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.py @@bad\n"
        self.assertEqual(owners_for(content, "a.py"), {"a.py": ("@default",)})


class TestAuditOwnership(unittest.TestCase):
    def test_reports_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("src/ @src\n", ["src/a.py", "README.md", "setup.cfg", "src/b.py"])
        self.assertEqual(report.unowned, ("README.md", "setup.cfg"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_owner_without_handles_leaves_files_unowned(self) -> None:
        report = audit_ownership("* @default\n/generated/\n", ["generated/x.py", "a.py"])
        self.assertEqual(report.unowned, ("generated/x.py",))

    def test_dead_rule_is_shadowed_by_later_rules(self) -> None:
        content = "*.py @py\nsrc/ @src\n/tools/ @tools\n"
        report = audit_ownership(content, ["src/a.py", "tools/b.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", (2, 3)),))

    def test_rule_winning_any_file_is_not_dead(self) -> None:
        report = audit_ownership("*.py @py\nsrc/ @src\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_reports_invalid_owner_handles(self) -> None:
        content = "* @ok @-bad dev@example.com not-an-owner\n"
        report = audit_ownership(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "@-bad"), InvalidOwner(1, "*", "not-an-owner")),
        )
        self.assertEqual(report.unowned, ("a.py",))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\nsrc/ @c @a\n"
        paths = ["src/x.py", "z.md", "src/y.py", "src/x.py"]
        report = audit_ownership(content, paths)
        self.assertEqual(report.owner_counts, (("@a", 3), ("@c", 2), ("@b", 1)))
        self.assertEqual(report, audit_ownership(content, reversed(paths)))
        self.assertEqual(report.total, 3)

    def test_coverage_is_rounded_and_full_without_files(self) -> None:
        report = audit_ownership("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_ownership("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
