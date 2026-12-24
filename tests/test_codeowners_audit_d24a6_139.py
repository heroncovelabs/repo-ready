import unittest

from repo_ready.codeowners_audit_d24a6_139 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        for token in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@all",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "pkg/build/out.o"), ("@ci",))
        self.assertEqual(owners_of("*.md @docs\n", "a/b/c.md"), ("@docs",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @ci\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@ci",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @api\n", "sub/docs/api/x.md"), ())

    def test_directory_prefix_owns_descendants(self) -> None:
        self.assertEqual(owners_of("/apps @apps\n", "apps/web/index.ts"), ("@apps",))
        self.assertEqual(owners_of("apps/ @apps\n", "apps"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/b.md"), ())

    def test_wildcards_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/src/*.py @py\n", "src/pkg/a.py"), ())
        self.assertEqual(owners_of("/src/?.py @py\n", "src/a.py"), ("@py",))

    def test_double_star(self) -> None:
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x"), ("@ops",))
        self.assertEqual(owners_of("/src/**/test_*.py @qa\n", "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of("/src/**/test_*.py @qa\n", "src/x/y/test_a.py"), ("@qa",))
        self.assertEqual(owners_of("/data/** @data\n", "data/x/y.csv"), ("@data",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# ownership\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "/docs/ @docs\n"
        "/missing/ @ghost\n"
        "*.txt bad-handle\n"
    )
    FILES = ["src/app.py", "src/util.py", "docs/index.md", "README.md", "notes.txt"]

    def test_unowned_paths_and_coverage(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(report.unowned, ("README.md", "notes.txt"))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report.owners["src/app.py"], ("@core", "@py"))

    def test_dead_rules_report_shadowing_lines(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], (3,)), DeadRule(rules[3], ())),
        )

    def test_invalid_owners(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        report = audit_ownership(self.CONTENT, reversed(self.FILES + ["src/app.py"]))
        self.assertEqual(
            list(report.owner_counts.items()), [("@core", 2), ("@docs", 1), ("@py", 2)]
        )
        self.assertEqual(list(report.owners), sorted(self.FILES))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())

    def test_coverage_is_rounded(self) -> None:
        report = audit_ownership("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
