import unittest

from repo_ready.codeowners_audit_d25o3_157 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    resolve_file_owners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return resolve_file_owners(parse_codeowners(content), paths)


class TestParsing(unittest.TestCase):
    def test_comments_are_ignored(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n"
        self.assertEqual(owners_of(content, "a.py"), {"a.py": ("@py",)})

    def test_directory_prefix_owns_nested_files(self) -> None:
        resolved = owners_of("docs/ @docs\n", "docs/a.md", "docs/deep/b.md", "src/docs")
        self.assertEqual(
            resolved,
            {"docs/a.md": ("@docs",), "docs/deep/b.md": ("@docs",), "src/docs": ()},
        )

    def test_glob_wildcards(self) -> None:
        content = "/src/*.py @py\n/assets/**/*.png @design\n"
        resolved = owners_of(
            content, "src/a.py", "src/pkg/b.py", "assets/x/y/logo.png", "assets/logo.png"
        )
        self.assertEqual(resolved["src/a.py"], ("@py",))
        self.assertEqual(resolved["src/pkg/b.py"], ())
        self.assertEqual(resolved["assets/x/y/logo.png"], ("@design",))
        self.assertEqual(resolved["assets/logo.png"], ("@design",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        resolved = owners_of(content, "README.md", "src/app.py", "src/legacy/old.py")
        self.assertEqual(
            resolved,
            {
                "README.md": ("@everyone",),
                "src/app.py": ("@py",),
                "src/legacy/old.py": ("@legacy",),
            },
        )

    def test_reordering_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(
            owners_of(content, "src/legacy/old.py"), {"src/legacy/old.py": ("@everyone",)}
        )

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @everyone\n/vendor/\n", "vendor/lib.c"), {"vendor/lib.c": ()})

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @everyone\n*.py @bad!handle\n"
        self.assertEqual(owners_of(content, "a.py"), {"a.py": ("@everyone",)})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        resolved = owners_of("build/ @ci\n", "build/out.o", "pkg/build/out.o")
        self.assertEqual(resolved, {"build/out.o": ("@ci",), "pkg/build/out.o": ("@ci",)})

    def test_leading_slash_anchors_at_root(self) -> None:
        resolved = owners_of("/build/ @ci\n", "build/out.o", "pkg/build/out.o")
        self.assertEqual(resolved, {"build/out.o": ("@ci",), "pkg/build/out.o": ()})

    def test_inner_slash_anchors_at_root(self) -> None:
        resolved = owners_of("docs/api @api\n", "docs/api/index.md", "site/docs/api/index.md")
        self.assertEqual(resolved, {"docs/api/index.md": ("@api",), "site/docs/api/index.md": ()})


class TestAudit(unittest.TestCase):
    def test_unowned_files(self) -> None:
        report = audit_coverage("/src/ @dev\n", ["src/a.py", "README.md", "tools/x.sh"])
        self.assertEqual(report.unowned, ("README.md", "tools/x.sh"))
        self.assertEqual(report.owned, 1)
        self.assertEqual(report.coverage_percent, 33.33)

    def test_shadowed_dead_rule(self) -> None:
        content = "*.py @py\n* @everyone\n"
        report = audit_coverage(content, ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", "shadowed", (2,)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @everyone\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_unmatched_dead_rule(self) -> None:
        report = audit_coverage("* @everyone\n/missing/ @ghost\n", ["a.py"])
        self.assertEqual(report.dead_rules, (DeadRule(2, "/missing/", "unmatched"),))

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok user@example.com @bad_name\ndocs/ not-a-handle @org/team\n"
        report = audit_coverage(content, ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(1, "*", "@bad_name"),
                InvalidOwner(2, "docs/", "not-a-handle"),
            ),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alice @bob\n/docs/ @bob\n"
        paths = ["docs/a.md", "x.py", "y.py", "README.md", "x.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.owner_counts, {"@alice": 2, "@bob": 3, "@zed": 1})
        self.assertEqual(list(report.owner_counts), ["@alice", "@bob", "@zed"])
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(audit_coverage(content, reversed(paths)), report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
