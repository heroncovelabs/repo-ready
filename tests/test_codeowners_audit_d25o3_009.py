import unittest

from repo_ready.codeowners_audit_d25o3_009 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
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

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "a/b/Makefile"), ("@m",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @b\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/api @d\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/apps/ @a\n", "apps/web/src/main.ts"), ("@a",))
        self.assertEqual(owners_of("/apps/ @a\n", "apps"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_wildcards_do_not_cross_slash(self) -> None:
        content = "/src/*.py @py\n/v?.txt @v\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/pkg/app.py"), ())
        self.assertEqual(owners_of(content, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(content, "v10.txt"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("/docs/** @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad--name", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# repository owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/legacy/ @old\n"
        "*.py @py octocat\n"
        "/missing/ @ghost\n"
        "/src/api/ @core @api\n"
    )
    FILES = [
        "src/api/routes.py",
        "src/legacy/old.py",
        "src/main.c",
        "README.md",
        "scripts/build.sh",
        "LICENSE",
        "README.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_resolves_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.report.owners_by_file,
            {
                "LICENSE": (),
                "README.md": ("@docs",),
                "scripts/build.sh": (),
                "src/api/routes.py": ("@core", "@api"),
                "src/legacy/old.py": ("@py", "octocat"),
                "src/main.c": ("@core",),
            },
        )

    def test_reports_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("LICENSE", "scripts/build.sh"))

    def test_reports_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "octocat"),))

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@api", 1), ("@core", 2), ("@docs", 1), ("@py", 1), ("octocat", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 66.67)
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(OwnerRule(1, "*", ("@all",)), "unmatched"),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing here\n", ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.owner_file_counts, {})
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
