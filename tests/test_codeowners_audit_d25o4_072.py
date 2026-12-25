import unittest

from repo_ready.codeowners_audit_d25o4_072 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    winning_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return audit_coverage(content, [path]).effective_owners[path]


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n/docs/ @org/docs\n")
        self.assertEqual(
            rules,
            (CodeownersRule(3, "*.py", ("@py",)), CodeownersRule(4, "/docs/", ("@org/docs",))),
        )


class TestPrecedence(unittest.TestCase):
    content = "* @default\n*.js @js\n/web/ @web\n/web/legacy/*.js @legacy\n"

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners_of(self.content, "README.md"), ("@default",))
        self.assertEqual(owners_of(self.content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(self.content, "web/a.js"), ("@web",))
        self.assertEqual(owners_of(self.content, "web/legacy/a.js"), ("@legacy",))

    def test_reordering_changes_winner(self) -> None:
        self.assertEqual(owners_of("*.js @js\n* @default\n", "a.js"), ("@default",))

    def test_winning_rule_returns_last_match(self) -> None:
        rules = parse_codeowners("* @a\n*.md @b\n")
        self.assertEqual(winning_rule(rules, "x.md"), rules[1])
        self.assertIsNone(winning_rule(parse_codeowners("*.md @b\n"), "x.py"))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "pkg/build/out.txt"), ("@ci",))
        self.assertEqual(owners_of("*.md @docs\n", "a/b/c.md"), ("@docs",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @ci\n", "build/out.txt"), ("@ci",))
        self.assertEqual(owners_of("/build/ @ci\n", "pkg/build/out.txt"), ())
        self.assertEqual(owners_of("docs/api @api\n", "src/docs/api/x"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "src/a/b/c.py"), ("@src",))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("/src/**/test_*.py @qa\n", "src/a/b/test_x.py"), ("@qa",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @dev\n/src/generated/\n", ["src/a.py", "README.md", "src/generated/x.py"]
        )
        self.assertEqual(report.unowned, ("README.md", "src/generated/x.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_dead_rules(self) -> None:
        report = audit_coverage(
            "*.py @py\n/src/ @dev\n/tests/ @qa\n/vendor/ @ext\n",
            ["src/a.py", "src/b.py", "tests/test_a.py"],
        )
        rules = parse_codeowners("*.py @py\n/src/ @dev\n/tests/ @qa\n/vendor/ @ext\n")
        self.assertEqual(
            report.dead_rules, (DeadRule(rules[0], (2, 3)), DeadRule(rules[3], ()))
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @dev\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owners_are_reported_and_ignored(self) -> None:
        report = audit_coverage("* @ok\n*.py @-bad not-an-owner\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(2, "@-bad"), InvalidOwner(2, "not-an-owner"))
        )
        self.assertEqual(report.effective_owners, {"a.py": ("@ok",)})
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @org/team\n"
        paths = ["b.py", "a.py", "README", "a.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.owner_file_counts, {"@amy": 2, "@org/team": 2, "@zed": 1})
        self.assertEqual(list(report.owner_file_counts), ["@amy", "@org/team", "@zed"])
        self.assertEqual(list(report.effective_owners), ["README", "a.py", "b.py"])
        self.assertEqual(report, audit_coverage(content, reversed(paths)))
        self.assertEqual(report.coverage_percent, 100.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
