import unittest

from repo_ready.codeowners_audit_d27o9b_172 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestParse(unittest.TestCase):
    def test_comments_globs_and_directories(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\ndocs/ @org/docs\n")
        self.assertEqual(
            rules,
            (CodeownersRule(3, "*.py", ("@py",)), CodeownersRule(4, "docs/", ("@org/docs",))),
        )


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(
            owners_of(content, "README.md", "tool.py", "src/app.py"),
            {"README.md": ("@all",), "src/app.py": ("@src",), "tool.py": ("@py",)},
        )

    def test_earlier_rule_wins_when_listed_last(self) -> None:
        content = "src/ @src\n* @all\n"
        self.assertEqual(owners_of(content, "src/app.py"), {"src/app.py": ("@all",)})

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @all\ngenerated/\n"
        self.assertEqual(owners_of(content, "generated/x.py"), {"generated/x.py": ()})

    def test_invalid_owner_line_is_ignored(self) -> None:
        content = "* @all\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), {"a.py": ("@all",)})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        resolved = owners_of("build/ @ci\n", "build/out", "pkg/build/out")
        self.assertEqual(resolved, {"build/out": ("@ci",), "pkg/build/out": ("@ci",)})

    def test_leading_slash_anchors_at_root(self) -> None:
        resolved = owners_of("/build/ @ci\n", "build/out", "pkg/build/out")
        self.assertEqual(resolved, {"build/out": ("@ci",), "pkg/build/out": ()})

    def test_inner_slash_anchors_at_root(self) -> None:
        resolved = owners_of("docs/*.md @docs\n", "docs/a.md", "x/docs/a.md", "docs/sub/b.md")
        self.assertEqual(
            resolved, {"docs/a.md": ("@docs",), "docs/sub/b.md": (), "x/docs/a.md": ()}
        )

    def test_double_star_spans_directories(self) -> None:
        resolved = owners_of("/src/**/test_*.py @qa\n", "src/test_a.py", "src/x/y/test_b.py")
        self.assertEqual(resolved, {"src/test_a.py": ("@qa",), "src/x/y/test_b.py": ("@qa",)})


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("src/ @dev\n", ["src/a.py", "README.md", "setup.cfg", "src/b.py"])
        self.assertEqual(report.unowned, ("README.md", "setup.cfg"))
        self.assertEqual((report.owned, report.total), (2, 4))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules_unmatched_and_shadowed(self) -> None:
        content = "*.py @py\n/legacy/ @old\n* @all\n"
        report = audit_coverage(content, ["a.py", "src/b.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3,)),
                DeadRule(2, "/legacy/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "README.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok @bad_name\ndocs/ @-dash user@example.com\n"
        report = audit_coverage(content, ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(1, "*", "@bad_name"),
                InvalidOwner(2, "docs/", "@-dash"),
            ),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alice @org/core\n"
        paths = ["b.py", "a.py", "notes.txt", "a.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.owner_counts, (("@alice", 2), ("@org/core", 2), ("@zed", 1)))
        self.assertEqual(report, audit_coverage(content, reversed(paths)))
        self.assertEqual([path for path, _ in report.owners], ["a.py", "b.py", "notes.txt"])

    def test_coverage_percent_rounds_and_handles_empty(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
