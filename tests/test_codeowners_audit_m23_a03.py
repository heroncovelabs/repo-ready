import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_m23_a03 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    find_dead_rules,
    resolve_effective_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_effective_owners(parse_codeowners(content), [path])[path]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "src/ @src\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@everyone",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))

    def test_comments_are_ignored(self) -> None:
        content = "# owners\n*.md @docs  # trailing\n"
        self.assertEqual(owners_of(content, "a/b.md"), ("@docs",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "pkg/build/out.o"), ("@ci",))
        self.assertEqual(owners_of("*.js @web\n", "a/b/c.js"), ("@web",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build/ @ci\n", "build/out.o"), ("@ci",))
        self.assertEqual(owners_of("/build/ @ci\n", "pkg/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("docs/api @docs\n", "docs/api/index.md"), ("@docs",))
        self.assertEqual(owners_of("docs/api @docs\n", "site/docs/api/index.md"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @docs\n", "docs/sub/a.md"), ("@docs",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self) -> None:
        rules = parse_codeowners("src/*.py @py\nsrc/ @src\n")
        self.assertEqual(
            find_dead_rules(rules, ["src/a.py", "src/b.txt"]),
            (DeadRule(1, "src/*.py", "shadowed", (2,)),),
        )

    def test_partially_overridden_rule_is_alive(self) -> None:
        rules = parse_codeowners("* @everyone\nsrc/ @src\n")
        self.assertEqual(find_dead_rules(rules, ["src/a.py", "README.md"]), ())

    def test_rule_matching_nothing_is_unmatched(self) -> None:
        rules = parse_codeowners("* @everyone\n*.go @go\n")
        self.assertEqual(
            find_dead_rules(rules, ["app.py"]),
            (DeadRule(2, "*.go", "unmatched"),),
        )

    def test_rule_with_invalid_owner_is_not_reported_dead(self) -> None:
        rules = parse_codeowners("*.go bad handle\n")
        self.assertEqual(find_dead_rules(rules, ["app.py"]), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# root owners\n"
        "*.py @py @lead\n"
        "/docs/ @org/docs\n"
        "docs/*.md @writer\n"
        "/vendor/\n"
        "*.rb @ruby bad!handle\n"
    )
    PATHS = [
        "app.py",
        "lib/util.py",
        "docs/guide.md",
        "docs/img/logo.png",
        "vendor/lib.py",
        "Makefile",
        "app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_ownership(self.CONTENT, self.PATHS)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("Makefile", ()),
                ("app.py", ("@py", "@lead")),
                ("docs/guide.md", ("@writer",)),
                ("docs/img/logo.png", ("@org/docs",)),
                ("lib/util.py", ("@py", "@lead")),
                ("vendor/lib.py", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "vendor/lib.py"))

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "*.rb", "bad!handle"),))

    def test_dead_rules_exclude_rules_with_invalid_owners(self) -> None:
        self.assertEqual(self.report.dead_rules, ())

    def test_owner_counts_are_ordered_by_count_then_name(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@lead", 2), ("@py", 2), ("@org/docs", 1), ("@writer", 1)),
        )

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.report.total, 6)
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_report_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.PATHS)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_no_rules_leaves_every_file_unowned(self) -> None:
        report = audit_ownership("# nothing here\n", ["a.py", "b.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
