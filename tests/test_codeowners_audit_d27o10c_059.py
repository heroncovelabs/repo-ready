import unittest

from repo_ready.codeowners_audit_d27o10c_059 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# top comment\n\n*.py @py-team  # trailing comment\n\\#notes @docs\n/build/\n"
        )
        self.assertEqual(
            [(r.line, r.pattern, r.owners) for r in rules],
            [(3, "*.py", ("@py-team",)), (4, "\\#notes", ("@docs",)), (5, "/build/", ())],
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        rules = parse_codeowners("\\#notes @docs\n")
        self.assertEqual(effective_owners(rules, "#notes"), ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.js @js\n/web/ @web\n")
        self.assertEqual(effective_owners(rules, "README.md"), ("@default",))
        self.assertEqual(effective_owners(rules, "lib/app.js"), ("@js",))
        self.assertEqual(effective_owners(rules, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/web/ @web\n*.js @js\n")
        self.assertEqual(effective_owners(rules, "web/app.js"), ("@js",))

    def test_rule_without_owners_unassigns(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @default\n*.md @bad!handle\n")
        self.assertEqual(effective_owners(rules, "README.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def owners(self, content: str, path: str) -> tuple[str, ...]:
        return effective_owners(parse_codeowners(content), path)

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(self.owners("docs @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(self.owners("docs @d\n", "src/docs/a.md"), ("@d",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(self.owners("/docs @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(self.owners("/docs @d\n", "src/docs/a.md"), ())
        self.assertEqual(self.owners("src/docs @d\n", "lib/src/docs/a.md"), ())

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertEqual(self.owners("build/ @b\n", "out/build/x.o"), ("@b",))
        self.assertEqual(self.owners("build/ @b\n", "build"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertEqual(self.owners("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(self.owners("docs/* @d\n", "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(self.owners("src/**/test_*.py @qa\n", "src/a/b/test_x.py"), ("@qa",))
        self.assertEqual(self.owners("src/**/test_*.py @qa\n", "src/test_x.py"), ("@qa",))
        self.assertEqual(self.owners("**/logs @ops\n", "a/logs/today.txt"), ("@ops",))
        self.assertEqual(self.owners("/data/** @ops\n", "data/x/y.csv"), ("@ops",))

    def test_question_mark_matches_single_character(self) -> None:
        self.assertEqual(self.owners("v?.txt @r\n", "v1.txt"), ("@r",))
        self.assertEqual(self.owners("v?.txt @r\n", "v10.txt"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@a--b", "@" + "x" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(handle), handle)

    def test_audit_reports_invalid_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle\n/src/ @org/\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "@org/")),
        )


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @core\n*.md @docs\n",
            ["src/a.py", "README.md", "setup.cfg", "tools/run.sh", "./src/a.py"],
        )
        self.assertEqual(report.unowned, ("setup.cfg", "tools/run.sh"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(
            report.owners,
            {"README.md": ("@docs",), "setup.cfg": (), "src/a.py": ("@core",), "tools/run.sh": ()},
        )

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n/src/ @core @a\n"
        files = ["src/x.py", "src/y.py", "z.txt", "w.txt", "v.txt"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, {"@a": 5, "@b": 3, "@core": 2})
        self.assertEqual(list(report.owner_counts), ["@a", "@b", "@core"])
        self.assertEqual(audit_coverage(content, reversed(files)), report)

    def test_coverage_rounding_and_empty_list(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        report = audit_coverage(
            "*.py @py\n/legacy/ @old\n* @all\n/src/ @core\n",
            ["src/a.py", "lib/b.py", "README.md"],
        )
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3, 4)),
                DeadRule(2, "/legacy/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @core\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())


if __name__ == "__main__":
    unittest.main()
