import unittest

from repo_ready.codeowners_audit_d26o8b_021 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_for(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes @doc\n/docs/ @doc\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@doc",)),
                OwnerRule(5, "/docs/", ("@doc",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_for("\\#notes @doc\n", "#notes"), ("@doc",))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_for(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_for(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_for(content, "README.md"), ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(owners_for(content, "src/app.py"), ("@all",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_for(content, "vendor/lib.c"), ())

    def test_invalid_owner_line_is_skipped(self) -> None:
        content = "* @all\n/src/ not-a-handle\n"
        self.assertEqual(owners_for(content, "src/app.py"), ("@all",))


class PatternTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_for("build/ @ci\n", "a/b/build/out.o"), ("@ci",))
        self.assertEqual(owners_for("*.md @doc\n", "deep/dir/x.md"), ("@doc",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @ci\n"
        self.assertEqual(owners_for(content, "build/out.o"), ("@ci",))
        self.assertEqual(owners_for(content, "a/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "apps/web @web\n"
        self.assertEqual(owners_for(content, "apps/web/index.ts"), ("@web",))
        self.assertEqual(owners_for(content, "x/apps/web/index.ts"), ())

    def test_directory_prefix_requires_directory(self) -> None:
        content = "/docs/ @doc\n"
        self.assertEqual(owners_for(content, "docs/a/b.md"), ("@doc",))
        self.assertEqual(owners_for(content, "docs"), ())
        self.assertEqual(owners_for(content, "docsite/a.md"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @doc\n"
        self.assertEqual(owners_for(content, "docs/a.md"), ("@doc",))
        self.assertEqual(owners_for(content, "docs/sub/a.md"), ())

    def test_double_star_wildcards(self) -> None:
        self.assertEqual(owners_for("**/logs @ops\n", "x/y/logs/a.txt"), ("@ops",))
        self.assertEqual(owners_for("/lib/** @lib\n", "lib/a/b.c"), ("@lib",))
        self.assertEqual(owners_for("a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_for("a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))

    def test_question_mark_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_for("/a?c @q\n", "abc"), ("@q",))
        self.assertEqual(owners_for("/a?c @q\n", "a/c"), ())


class OwnerHandleTests(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class AuditTests(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @src @org/core\n"
        "*.rb @ruby\n"
        "/docs/ bad_handle\n"
        "/src/legacy/ @legacy\n"
    )
    FILES = [
        "src/app.py",
        "src/legacy/old.py",
        "tools/run.py",
        "docs/index.md",
        "README.md",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ()),
                ("docs/index.md", ()),
                ("src/app.py", ("@src", "@org/core")),
                ("src/legacy/old.py", ("@legacy",)),
                ("tools/run.py", ("@py",)),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "docs/index.md"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(4, "*.rb", "no-match"),),
        )

    def test_fully_shadowed_rule_is_dead(self) -> None:
        report = audit_coverage("/src/a.py @a\n/src/ @src\n", ["src/a.py", "src/b.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/a.py", "shadowed", (2,)),))

    def test_partially_shadowed_rule_is_alive(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @src\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(
            self.report.invalid_owners,
            (InvalidOwner(5, "/docs/", "bad_handle"),),
        )

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@legacy", 1), ("@org/core", 1), ("@py", 1), ("@src", 1)),
        )
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_owner_counts_order_by_count_then_name(self) -> None:
        report = audit_coverage("* @b\n/x/ @a @b\n", ["x/1", "x/2", "y"])
        self.assertEqual(report.owner_counts, (("@b", 3), ("@a", 2)))

    def test_coverage_rounding_and_empty_input(self) -> None:
        report = audit_coverage("/a @a\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)


if __name__ == "__main__":
    unittest.main()
