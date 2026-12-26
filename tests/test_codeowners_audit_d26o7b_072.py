import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d26o7b_072 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return effective_owners(parse_codeowners(content), paths)


class TestParsingAndMatching(unittest.TestCase):
    def test_comments_are_ignored(self) -> None:
        content = "# header\n\n*.md @docs  # trailing\n"
        self.assertEqual(owners_of(content, "README.md"), {"README.md": ("@docs",)})

    def test_directory_prefix_owns_nested_files(self) -> None:
        owners = owners_of("docs/ @docs\n", "docs/a/b.md", "src/docs.py")
        self.assertEqual(owners, {"docs/a/b.md": ("@docs",), "src/docs.py": ()})

    def test_glob_wildcards(self) -> None:
        content = "*.py @py\n/src/**/test_?.py @qa\n"
        owners = owners_of(content, "lib/x.py", "src/a/b/test_1.py", "src/test_12.py")
        self.assertEqual(
            owners,
            {
                "lib/x.py": ("@py",),
                "src/a/b/test_1.py": ("@qa",),
                "src/test_12.py": ("@py",),
            },
        )


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        owners = owners_of(content, "README.md", "lib/app.js", "web/app.js")
        self.assertEqual(
            owners,
            {"README.md": ("@default",), "lib/app.js": ("@js",), "web/app.js": ("@web",)},
        )

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), {"web/app.js": ("@js",)})

    def test_later_rule_without_owners_unowns(self) -> None:
        content = "* @default\n/vendor/\n"
        report = audit_coverage(content, ["vendor/lib.c", "main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))


class TestAnchoring(unittest.TestCase):
    def test_anchored_pattern_matches_only_at_root(self) -> None:
        owners = owners_of("/build @ops\n", "build/out.o", "pkg/build/out.o")
        self.assertEqual(owners, {"build/out.o": ("@ops",), "pkg/build/out.o": ()})

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        owners = owners_of("build @ops\n", "build/out.o", "pkg/build/out.o")
        self.assertEqual(owners, {"build/out.o": ("@ops",), "pkg/build/out.o": ("@ops",)})

    def test_inner_slash_anchors_pattern(self) -> None:
        owners = owners_of("app/config @ops\n", "app/config/a.yml", "x/app/config/a.yml")
        self.assertEqual(owners, {"app/config/a.yml": ("@ops",), "x/app/config/a.yml": ()})


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        content = "/src/a.py @old\n*.py @py\n"
        report = audit_coverage(content, ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/a.py", "shadowed", (2,)),))

    def test_unmatched_rule_is_dead(self) -> None:
        report = audit_coverage("* @all\n/missing/ @ghost\n", ["a.txt"])
        self.assertEqual(report.dead_rules, (DeadRule(2, "/missing/", "unmatched"),))

    def test_partially_overridden_rule_is_live(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_handles_are_reported_and_rule_is_ignored(self) -> None:
        content = "* @all\n*.py @bad_name team-without-at @org/py\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(2, "*.py", "@bad_name"),
                InvalidOwner(2, "*.py", "team-without-at"),
            ),
        )
        self.assertEqual(report.owners, (("a.py", ("@all",)),))
        self.assertEqual(report.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_percentage(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.unowned, ("b.md", "c.md"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @py dev@example.com\n"
        paths = ["z.py", "./y.py", "x.txt", "z.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.total, 3)
        self.assertEqual(
            report.owner_counts,
            (("@py", 2), ("dev@example.com", 2), ("@a", 1), ("@b", 1)),
        )
        self.assertEqual(report, audit_coverage(content, reversed(paths)))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a", "b/c"])
        self.assertEqual(report.unowned, ("a", "b/c"))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
