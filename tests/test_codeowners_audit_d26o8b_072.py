import unittest

from repo_ready.codeowners_audit_d26o8b_072 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing comment\n"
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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n*.js @js\n", "web/app.js"), ("@js",))

    def test_later_rule_without_owners_unowns_path(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "a/b/Makefile"), ("@m",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "x/docs/api/index.md"), ())

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())
        self.assertEqual(owners_of("logs/ @l\n", "logs/today.txt"), ("@l",))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("/src/*.py @p\n", "src/pkg/a.py"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("/src/**/test_*.py @t\n", "src/a/b/test_x.py"), ("@t",))
        self.assertEqual(owners_of("/src/**/test_*.py @t\n", "src/test_x.py"), ("@t",))
        self.assertEqual(owners_of("/assets/** @a\n", "assets/img/logo.png"), ("@a",))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "*.py @py\n/docs/ @docs\n", ["src/a.py", "docs/x.md", "README.md", "Makefile"]
        )
        self.assertEqual(report.unowned, ("Makefile", "README.md"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.owners_by_path["src/a.py"], ("@py",))

    def test_coverage_is_rounded_and_empty_list_is_full(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.js @js\n/web/ @web\n/missing/ @m\n* @default\n"
        report = audit_coverage(content, ["web/app.js", "lib/util.js"])
        rules = parse_rules(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "shadowed", (4,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @default\n*.js @js\n", ["a.js", "b.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad-handle\n*.md @fine\n", ["a.md", "b.txt"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(1, "bad-handle"),))
        self.assertEqual(report.unowned, ("b.txt",))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alice @bob\n"
        files = ["b.py", "a.py", "README.md", "a.py"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_file_counts, {"@alice": 2, "@bob": 2, "@zed": 1})
        self.assertEqual(list(report.owner_file_counts), ["@alice", "@bob", "@zed"])
        self.assertEqual(list(report.owners_by_path), ["README.md", "a.py", "b.py"])
        self.assertEqual(audit_coverage(content, reversed(files)), report)


if __name__ == "__main__":
    unittest.main()
