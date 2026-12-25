import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_d24e1_175 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    effective_owners,
    parse_codeowners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestParsing(unittest.TestCase):
    def test_comments_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # inline\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py",)),))

    def test_directory_prefix_owns_nested_files(self) -> None:
        owners = owners_of("docs/ @docs\n", "docs/a/b.md", "src/docs.md")
        self.assertEqual(owners, {"docs/a/b.md": ("@docs",), "src/docs.md": ()})

    def test_glob_wildcards(self) -> None:
        content = "*.md @md\n/src/**/test_*.py @qa\n/lib/?.c @c\n"
        owners = owners_of(content, "a/b/README.md", "src/x/y/test_z.py", "lib/a.c", "lib/ab.c")
        self.assertEqual(
            owners,
            {
                "a/b/README.md": ("@md",),
                "lib/a.c": ("@c",),
                "lib/ab.c": (),
                "src/x/y/test_z.py": ("@qa",),
            },
        )


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        owners = owners_of(content, "README", "tool.py", "src/app.py")
        self.assertEqual(
            owners, {"README": ("@all",), "src/app.py": ("@src",), "tool.py": ("@py",)}
        )

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/app.py"), {"src/app.py": ("@py",)})

    def test_later_rule_without_owners_unowns(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.js"), {"vendor/lib.js": ()})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        owners = owners_of("build/ @build\n", "build/out", "pkg/build/out")
        self.assertEqual(owners, {"build/out": ("@build",), "pkg/build/out": ("@build",)})

    def test_leading_slash_anchors_to_root(self) -> None:
        owners = owners_of("/build/ @build\n", "build/out", "pkg/build/out")
        self.assertEqual(owners, {"build/out": ("@build",), "pkg/build/out": ()})

    def test_inner_slash_anchors_to_root(self) -> None:
        owners = owners_of("docs/api @api\n", "docs/api/x.md", "web/docs/api/x.md")
        self.assertEqual(owners, {"docs/api/x.md": ("@api",), "web/docs/api/x.md": ()})


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership("/src/ @dev\n", ["src/a.py", "README.md", "setup.py"])
        self.assertEqual(report.unowned, ("README.md", "setup.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_no_files_is_full_coverage(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owners, {})

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @src\n/missing/ @nobody\n* @all\n"
        report = audit_ownership(content, ["src/a.py", "b.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_invalid_owner_rules_are_reported_and_ignored(self) -> None:
        report = audit_ownership("* @all\n*.py @ok bad-handle @-x\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.py", "bad-handle"), InvalidOwner(2, "*.py", "@-x")),
        )
        self.assertEqual(report.owners, {"a.py": ("@all",)})
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n/docs/ @docs @a\n"
        paths = ["docs/x.md", "z.txt", "y.txt", "docs/x.md", "./w.txt"]
        report = audit_ownership(content, paths)
        self.assertEqual(list(report.owners), ["docs/x.md", "w.txt", "y.txt", "z.txt"])
        self.assertEqual(list(report.owner_file_counts.items()), [("@a", 4), ("@b", 3), ("@docs", 1)])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_ownership(content, reversed(paths)), report)


if __name__ == "__main__":
    unittest.main()
