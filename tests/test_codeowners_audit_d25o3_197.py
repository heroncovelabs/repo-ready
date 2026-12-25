import unittest

from repo_ready.codeowners_audit_d25o3_197 import (
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n   \n/docs/ @org/docs\n"
        )
        self.assertEqual(
            rules,
            (OwnerRule(3, "*.py", ("@py-team",)), OwnerRule(5, "/docs/", ("@org/docs",))),
        )

    def test_escaped_hash_pattern(self) -> None:
        rules = parse_codeowners("\\#notes.txt @writer\n")
        self.assertEqual(rules[0].pattern, "\\#notes.txt")
        self.assertTrue(rules[0].matches("#notes.txt"))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "not-an-email@"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        content = "/src/app.js @specific\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@everyone",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build @builders\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@builders",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@builders",))
        self.assertEqual(owners_of(content, "pkg/builder.py"), ())

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        content = "/build @builders\nsrc/gen @gen\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@builders",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of(content, "src/gen/a.py"), ("@gen",))
        self.assertEqual(owners_of(content, "lib/src/gen/a.py"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "app/logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "/src/**/test_?.py @qa\n**/fixtures @qa-data\n"
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())
        self.assertEqual(owners_of(content, "a/b/fixtures/data.json"), ("@qa-data",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @py not_a_handle\n"
        self.assertEqual(owners_of(content, "main.py"), ("@everyone",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global owners\n"
        "*.md @docs\n"
        "/src/ @core @alice\n"
        "/src/legacy/ @legacy\n"
        "/src/ui/ @ui\n"
        "/old/ @gone\n"
        "*.py bogus\n"
        "/tools/\n"
    )
    FILES = [
        "README.md",
        "./src/core.py",
        "src/ui/button.py",
        "src/ui/style.css",
        "src/legacy/x.py",
        "scripts/run.sh",
        "tools/gen.py",
        "src/core.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ("@docs",)),
                ("scripts/run.sh", ()),
                ("src/core.py", ("@core", "@alice")),
                ("src/legacy/x.py", ("@legacy",)),
                ("src/ui/button.py", ("@ui",)),
                ("src/ui/style.css", ("@ui",)),
                ("tools/gen.py", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/run.sh", "tools/gen.py"))

    def test_dead_rules(self) -> None:
        dead = [(d.rule.line, d.reason, d.shadowed_by) for d in self.report.dead_rules]
        self.assertEqual(dead, [(6, "no-match", ())])

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        report = audit_coverage("/src/a/ @a\n/src/b/ @b\n/src/ @src\n", ["src/a/x", "src/b/y"])
        dead = [(d.rule.line, d.reason, d.shadowed_by) for d in report.dead_rules]
        self.assertEqual(dead, [(1, "shadowed", (3,)), (2, "shadowed", (3,))])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bogus"),))

    def test_owner_counts_are_deterministic(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@ui", 2), ("@alice", 1), ("@core", 1), ("@docs", 1), ("@legacy", 1)),
        )
        again = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(again, self.report)

    def test_coverage_percentage(self) -> None:
        self.assertEqual(self.report.total_files, 7)
        self.assertEqual(self.report.owned_files, 5)
        self.assertEqual(self.report.coverage_percent, 71.43)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "no-match")


if __name__ == "__main__":
    unittest.main()
