import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d24e1_251 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestEffectiveOwners(unittest.TestCase):
    def test_comments_are_ignored(self) -> None:
        content = "# header\n\n*.py @py  # trailing note\n"
        self.assertEqual(owners_of(content, "a.py"), {"a.py": ("@py",)})

    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(
            owners_of(content, "README.md", "lib/x.js", "web/app.js"),
            {
                "README.md": ("@default",),
                "lib/x.js": ("@js",),
                "web/app.js": ("@web",),
            },
        )

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), {"web/app.js": ("@default",)})

    def test_anchored_vs_unanchored_directory(self) -> None:
        paths = ("docs/a.md", "pkg/docs/b.md")
        self.assertEqual(
            owners_of("/docs/ @root-docs\n", *paths),
            {"docs/a.md": ("@root-docs",), "pkg/docs/b.md": ()},
        )
        self.assertEqual(
            owners_of("docs/ @any-docs\n", *paths),
            {"docs/a.md": ("@any-docs",), "pkg/docs/b.md": ("@any-docs",)},
        )

    def test_glob_wildcards(self) -> None:
        content = "docs/* @shallow\n/src/**/test_*.py @tests\n"
        self.assertEqual(
            owners_of(content, "docs/a.md", "docs/sub/b.md", "src/x/y/test_z.py", "src/z.py"),
            {
                "docs/a.md": ("@shallow",),
                "docs/sub/b.md": (),
                "src/x/y/test_z.py": ("@tests",),
                "src/z.py": (),
            },
        )

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        self.assertEqual(
            owners_of("* @all\n", "b\\c.txt", "a.txt", "a.txt"),
            {"a.txt": ("@all",), "b/c.txt": ("@all",)},
        )


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        content = "/src/ @dev\n/src/vendor/\n"
        report = audit_coverage(content, ["src/a.py", "src/vendor/lib.py", "README.md", "setup.py"])
        self.assertEqual(report.unowned, ("README.md", "setup.py", "src/vendor/lib.py"))
        self.assertEqual(report.coverage_percent, 25.0)

    def test_shadowed_and_unmatched_rules_are_dead(self) -> None:
        content = "*.py @old\n/legacy/ @legacy\n* @all\n/src/ @dev\n"
        report = audit_coverage(content, ["src/a.py", "tool.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], (3, 4)), DeadRule(rules[1], ())),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @dev\n", ["src/a.py", "README.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners_are_reported_and_rule_ignored(self) -> None:
        content = "* @all\n/src/ @dev not-a-handle @bad_name\n"
        report = audit_coverage(content, ["src/a.py"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(2, "/src/", "not-a-handle"),
                InvalidOwner(2, "/src/", "@bad_name"),
            ),
        )
        self.assertEqual(report.owners, {"src/a.py": ("@all",)})
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n/docs/ @docs dev@example.com\n/docs/api/ @a\n"
        paths = ["x.py", "y.py", "docs/a.md", "docs/api/b.md"]
        report = audit_coverage(content, paths)
        self.assertEqual(
            list(report.owner_counts.items()),
            [("@a", 3), ("@b", 2), ("@docs", 1), ("dev@example.com", 1)],
        )
        self.assertEqual(audit_coverage(content, reversed(paths)), report)

    def test_coverage_is_rounded_and_full_when_empty(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
