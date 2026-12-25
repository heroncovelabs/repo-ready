import unittest

from repo_ready.codeowners_audit_d25o5_009 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            [
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ],
        )

    def test_owner_validation(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "not-an-email@"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_order_reversed_changes_owner(self) -> None:
        content = "/src/ @src\n*.js @js\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@js",))

    def test_empty_owner_rule_unowns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_matches_root_only(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_trailing_slash_requires_directory(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs"), ())
        self.assertEqual(owners_of(content, "logs/today.txt"), ("@ops",))

    def test_single_star_segment_matches_direct_children(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "/src/**/test_*.py @qa\n**/fixtures @qa-data\n"
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/a/b/test_c.py"), ("@qa",))
        self.assertEqual(owners_of(content, "x/y/fixtures/data.json"), ("@qa-data",))

    def test_question_mark_does_not_cross_slash(self) -> None:
        content = "a?c @abc\n"
        self.assertEqual(owners_of(content, "abc"), ("@abc",))
        self.assertEqual(owners_of(content, "a/c"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @core\n*.md @docs\n")
        report = audit_ownership(rules, ["src/a.py", "./README.md", "setup.py", "tools/run.sh"])
        self.assertEqual(report.unowned, ("setup.py", "tools/run.sh"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.owners_by_path["README.md"], ("@docs",))

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        rules = parse_codeowners("*.py @py\n/old/ @legacy\n* @all\n")
        report = audit_ownership(rules, ["a.py", "b.txt"])
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed"), DeadRule(rules[1], "no-match")),
        )

    def test_invalid_owner_handles_reported_and_ignored(self) -> None:
        rules = parse_codeowners("* @good bad-handle\n/bin/ nobody\n")
        report = audit_ownership(rules, ["bin/tool", "main.c"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "nobody")),
        )
        self.assertEqual(report.owners_by_path["main.c"], ("@good",))
        self.assertEqual(report.unowned, ("bin/tool",))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        rules = parse_codeowners("* @zed\n*.py @alice @org/team\n")
        paths = ["b.py", "a.py", "c.txt", "a.py"]
        report = audit_ownership(rules, paths)
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@alice", 2), ("@org/team", 2), ("@zed", 1)],
        )
        self.assertEqual(report, audit_ownership(rules, reversed(paths)))
        self.assertEqual(report.coverage_percent, 100.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_ownership(parse_codeowners("a @a\n"), ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_ownership(parse_codeowners("* @a\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(parse_codeowners("* @a\n")[0], "no-match"),))


if __name__ == "__main__":
    unittest.main()
