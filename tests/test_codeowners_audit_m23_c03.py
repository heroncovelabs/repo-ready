import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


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

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    content = "* @default\n*.js @js\n/web/ @web\n"

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners_of(self.content, "README.md"), ("@default",))
        self.assertEqual(owners_of(self.content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(self.content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        reversed_content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(reversed_content, "web/app.js"), ("@js",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/x.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "src/build/out.o"), ("@b",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "src/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "site/docs/api/x.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "a/logs/today.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "a/logs"), ())

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("*.py @p\n", "deep/pkg/mod.py"), ("@p",))

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("src/**/test_*.py @t\n", "src/test_a.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test_*.py @t\n", "src/a/b/test_c.py"), ("@t",))
        self.assertEqual(owners_of("/assets/** @a\n", "assets/img/x.png"), ("@a",))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    def test_reports_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners(
            "/src/ @core\n*.md @docs\n",
            ["src/a.py", "README.md", "setup.cfg", "scripts/run.sh", "src/a.py"],
        )
        self.assertEqual(report.unowned, ("scripts/run.sh", "setup.cfg"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(list(report.assignments), sorted(report.assignments))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alpha @zed\n"
        files = ["b.py", "a.txt", "c.py"]
        report = audit_codeowners(content, files)
        self.assertEqual(report.owner_counts, {"@alpha": 2, "@zed": 3})
        self.assertEqual(list(report.owner_counts), ["@alpha", "@zed"])
        self.assertEqual(report, audit_codeowners(content, reversed(files)))

    def test_coverage_rounds_and_handles_empty_list(self) -> None:
        self.assertEqual(audit_codeowners("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_codeowners("a @x\n", []).coverage_percent, 100.0)

    def test_detects_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @early\n/src/ @src\nsrc/*.py @late\n/missing/ @ghost\n* @all\n"
        report = audit_codeowners(content, ["src/a.py", "src/b.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (5,)),
                DeadRule(rules[1], "shadowed", (5,)),
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[3], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())

    def test_reports_invalid_owner_handles(self) -> None:
        report = audit_codeowners("* @ok bad-handle @-nope\n/docs/ @docs\n", ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(1, "@-nope")),
        )
        self.assertEqual(report.dead_rules, ())


if __name__ == "__main__":
    unittest.main()
