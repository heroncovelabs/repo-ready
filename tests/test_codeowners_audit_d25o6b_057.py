import unittest

from repo_ready.codeowners_audit_d25o6b_057 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n/docs/ @docs  # inline\n*.py @py @org/core\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "/docs/", ("@docs",)),
                CodeownersRule(4, "*.py", ("@py", "@org/core")),
            ),
        )


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        content = "* @default\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(content, "web/docs/api/index.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/test_?.py @tests\n"
        self.assertEqual(owners_of(content, "docs/readme.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())
        self.assertEqual(owners_of(content, "a/b/test_x.py"), ("@tests",))
        self.assertEqual(owners_of(content, "a/b/test_xy.py"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("*.py @py\n/docs/ @docs\n", ["b.py", "docs/x.md", "Makefile", "c.txt"])
        self.assertEqual(report.unowned, ("Makefile", "c.txt"))
        self.assertEqual(report.owned, 2)
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_rounded_and_full_when_empty(self) -> None:
        report = audit_coverage("a @a\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_owner_counts_are_sorted_and_deduplicate_paths(self) -> None:
        report = audit_coverage(
            "* @zed\n*.py @py @org/core\n",
            ["b.py", "a.py", "./a.py", "README.md"],
        )
        self.assertEqual(list(report.owners), ["README.md", "a.py", "b.py"])
        self.assertEqual(list(report.owner_counts.items()), [("@org/core", 2), ("@py", 2), ("@zed", 1)])

    def test_shadowed_rule_is_dead(self) -> None:
        report = audit_coverage("*.py @old\n/src/ @src\n*.py @py\n", ["src/a.py", "b.py"])
        rules = parse_codeowners("*.py @old\n/src/ @src\n*.py @py\n")
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed", (3,)), DeadRule(rules[1], "shadowed", (3,))),
        )

    def test_unmatched_rule_is_dead(self) -> None:
        report = audit_coverage("* @all\n/missing/ @ghost\n", ["a.txt"])
        self.assertEqual(report.dead_rules, (DeadRule(CodeownersRule(2, "/missing/", ("@ghost",)), "unmatched"),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.txt", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_are_reported(self) -> None:
        report = audit_coverage("* @ok bad-handle @-nope\n*.py dev@example.com\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(1, "@-nope")),
        )
        self.assertEqual(report.owners, {"a.py": ("dev@example.com",)})
        self.assertEqual(report.dead_rules, ())


if __name__ == "__main__":
    unittest.main()
