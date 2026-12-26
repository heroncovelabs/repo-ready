import unittest

from repo_ready.codeowners_audit_d26o8b_184 import (
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\ndocs/\n"
        self.assertEqual(
            parse_codeowners(text),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @docs", "a/#notes"), ("@docs",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "@a--b"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(text, "README.md"), ("@all",))
        self.assertEqual(owners_of(text, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\nvendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py nobody\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        text = "build/ @ci\n"
        self.assertEqual(owners_of(text, "build/out.o"), ("@ci",))
        self.assertEqual(owners_of(text, "pkg/build/out.o"), ("@ci",))

    def test_leading_slash_anchors_to_root(self) -> None:
        text = "/build/ @ci\n"
        self.assertEqual(owners_of(text, "build/out.o"), ("@ci",))
        self.assertEqual(owners_of(text, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        text = "docs/api @api\n"
        self.assertEqual(owners_of(text, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(text, "site/docs/api/index.md"), ())

    def test_trailing_slash_does_not_match_file(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        text = "docs/* @docs\n"
        self.assertEqual(owners_of(text, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docs/sub/b.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.js @web\n", "a/b/c.js"), ("@web",))
        self.assertEqual(owners_of("file?.txt @t\n", "file1.txt"), ("@t",))
        self.assertEqual(owners_of("file?.txt @t\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/tests/ @qa\n", "x/y/tests/t.py"), ("@qa",))
        self.assertEqual(owners_of("src/**/gen.py @gen\n", "src/gen.py"), ("@gen",))
        self.assertEqual(owners_of("src/**/gen.py @gen\n", "src/a/b/gen.py"), ("@gen",))
        self.assertEqual(owners_of("lib/** @lib\n", "lib/a/b.c"), ("@lib",))

    def test_paths_are_normalized(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "./src\\a.py"), ("@src",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "# owners\n"
        "*.md @docs\n"
        "src/ @core @org/backend\n"
        "src/*.py @py\n"
        "/old/ @legacy\n"
        "tests/ not-a-handle\n"
        "src/api/ @api\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/api/handlers.py",
        "src/api/README.md",
        "tests/test_app.py",
        "Makefile",
        "./README.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.TEXT, self.FILES)

    def test_effective_owners_per_path(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "src/api/README.md": ("@api",),
                "src/api/handlers.py": ("@api",),
                "src/app.py": ("@py",),
                "tests/test_app.py": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "tests/test_app.py"))

    def test_dead_rules_are_matched_but_always_shadowed(self) -> None:
        self.assertEqual(
            [rule.line for rule in self.report.dead_rules],
            [3],
        )

    def test_unmatched_rule_is_not_dead(self) -> None:
        self.assertNotIn(5, [rule.line for rule in self.report.dead_rules])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, ((6, "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@api": 2, "@docs": 1, "@py": 1})
        self.assertEqual(list(self.report.owner_counts), ["@api", "@docs", "@py"])
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.TEXT, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.dead_rules, ())

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.py", "b.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
