import unittest

from repo_ready.codeowners_audit_d25o6a_072 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_rule,
    is_valid_owner,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_rules(content), path)
    return rule.owners if rule else ()


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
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

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@all",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\nMakefile @make\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/Makefile"), ("@make",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        content = "/build/ @build\napps/web/ @web\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())
        self.assertEqual(owners_of(content, "apps/web/index.ts"), ("@web",))
        self.assertEqual(owners_of(content, "x/apps/web/index.ts"), ())
        self.assertTrue(OwnerRule(1, "apps/web/", ()).anchored)
        self.assertFalse(OwnerRule(1, "build/", ()).anchored)

    def test_directory_prefix_owns_nested_files(self) -> None:
        content = "/docs @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b/c.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docsite/index.md"), ())

    def test_trailing_slash_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "*.js @js\nsrc/v?/ @v\n**/fixtures/** @fx\n/lib/**/test_*.py @t\n"
        self.assertEqual(owners_of(content, "a/b/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/v1/x.go"), ("@v",))
        self.assertEqual(owners_of(content, "src/v10/x.go"), ())
        self.assertEqual(owners_of(content, "a/fixtures/b/c.json"), ("@fx",))
        self.assertEqual(owners_of(content, "lib/test_a.py"), ("@t",))
        self.assertEqual(owners_of(content, "lib/x/y/test_a.py"), ("@t",))
        self.assertEqual(owners_of(content, "lib/x/a.py"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @all\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@all",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "/src/api/*.py @api-py\n"
        "*.rs @rust\n"
        "/tools/ @ghost bad_handle\n"
    )
    FILES = (
        "README.md",
        "src/main.py",
        "src/api/handler.py",
        "src/api/schema.json",
        "scripts/deploy.sh",
        "tools/gen.py",
        "./README.md",
    )

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_per_path(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "src/api/handler.py": ("@api-py",),
                "src/api/schema.json": ("@api", "@core"),
                "src/main.py": ("@core",),
                "tools/gen.py": (),
            },
        )
        self.assertEqual(list(self.report.owners_by_path), sorted(self.report.owners_by_path))

    def test_unowned_paths(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/deploy.sh", "tools/gen.py"))

    def test_dead_rules(self) -> None:
        rules = {rule.line: rule for rule in self.report.rules}
        self.assertEqual(self.report.dead_rules, (DeadRule(rules[6], ()),))

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        report = audit_coverage("/src/ @a\n*.py @py\n*.go @go\n", ["src/a.py", "src/b.go"])
        self.assertEqual(len(report.dead_rules), 1)
        self.assertEqual(report.dead_rules[0].rule.line, 1)
        self.assertEqual(report.dead_rules[0].shadowed_by, (2, 3))

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            {"@api": 1, "@api-py": 1, "@core": 2, "@docs": 1},
        )
        self.assertEqual(list(self.report.owner_counts), sorted(self.report.owner_counts))
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.owner_counts, {})

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing here\n", ["a.py", "b/c.py"])
        self.assertEqual(report.unowned, ("a.py", "b/c.py"))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
