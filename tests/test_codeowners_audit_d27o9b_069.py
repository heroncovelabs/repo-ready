import unittest

from repo_ready.codeowners_audit_d27o9b_069 import (
    DeadRule,
    InvalidHandle,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_handle,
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

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_unassigns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_handle_is_ignored(self) -> None:
        content = "* @default\n*.md @docs not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "src/build/out.o"), ("@b",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "src/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("docs/api @a\n", "docs/api/x.md"), ("@a",))
        self.assertEqual(owners_of("docs/api @a\n", "site/docs/api/x.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "app/logs/today.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(owners_of("**/tests/*.py @t\n", "a/b/tests/x.py"), ("@t",))
        self.assertEqual(owners_of("src/**/conf.yml @c\n", "src/conf.yml"), ("@c",))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())


class TestHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_handle(handle), handle)
        for handle in ("octocat", "@-bad", "@bad-", "@a/", "@" + "x" * 40, "dev@"):
            self.assertFalse(is_valid_handle(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global owners\n"
        "* @default\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "src/*.py @py\n"
        "/missing/ @ghost\n"
        "src/** @core @py\n"
        "/scripts/ @ops bad_handle\n"
        "/tmp/\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/util/io.py",
        "tmp/cache.bin",
        "scripts/run.sh",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": ("@docs",),
                "scripts/run.sh": ("@default",),
                "src/app.py": ("@core", "@py"),
                "src/util/io.py": ("@core", "@py"),
                "tmp/cache.bin": (),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("tmp/cache.bin",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(OwnerRule(4, "/src/", ("@core",)), "shadowed", (7,)),
                DeadRule(OwnerRule(5, "src/*.py", ("@py",)), "shadowed", (7,)),
                DeadRule(OwnerRule(6, "/missing/", ("@ghost",)), "unmatched"),
            ),
        )

    def test_invalid_handles(self) -> None:
        self.assertEqual(self.report.invalid_handles, (InvalidHandle(8, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts, {"@core": 2, "@default": 1, "@docs": 1, "@py": 2}
        )
        self.assertEqual(list(self.report.owner_counts), sorted(self.report.owner_counts))
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.txt", "b/c.txt", "d.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt", "d.txt"))
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.coverage_percent, 0.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.py", "c.txt"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @default\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(
            report.dead_rules, (DeadRule(OwnerRule(1, "*", ("@default",)), "unmatched"),)
        )


if __name__ == "__main__":
    unittest.main()
