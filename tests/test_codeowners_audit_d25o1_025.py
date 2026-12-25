import unittest

from repo_ready.codeowners_audit_d25o1_025 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        text = "# header\n\n*.py @py-team  # trailing comment\n  docs/ @docs\n"
        self.assertEqual(
            parse_codeowners(text),
            [Rule(3, "*.py", ("@py-team",)), Rule(4, "docs/", ("@docs",))],
        )

    def test_escaped_hash_is_part_of_pattern(self) -> None:
        self.assertEqual(parse_codeowners(r"\#notes.md @a"), [Rule(1, "#notes.md", ("@a",))])

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/"), [Rule(1, "vendor/", ())])


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rule = Rule(1, "build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))
        self.assertTrue(Rule(1, "*.md", ("@a",)).matches("a/b/README.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        rule = Rule(1, "/build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))
        nested = Rule(1, "src/app", ("@a",))
        self.assertTrue(nested.matches("src/app/main.py"))
        self.assertFalse(nested.matches("lib/src/app/main.py"))

    def test_directory_prefix_matches_descendants_only(self) -> None:
        rule = Rule(1, "docs/", ("@a",))
        self.assertTrue(rule.matches("docs/a/b.md"))
        self.assertTrue(rule.matches("x/docs/c.md"))
        self.assertFalse(rule.matches("docs"))

    def test_single_star_segment_matches_direct_children(self) -> None:
        rule = Rule(1, "docs/*", ("@a",))
        self.assertTrue(rule.matches("docs/intro.md"))
        self.assertFalse(rule.matches("docs/guide/intro.md"))

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertFalse(Rule(1, "/src/*.py", ("@a",)).matches("src/pkg/x.py"))
        self.assertTrue(Rule(1, "/src/?.py", ("@a",)).matches("src/x.py"))
        self.assertFalse(Rule(1, "/src/?.py", ("@a",)).matches("src/xy.py"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(Rule(1, "**/logs", ("@a",)).matches("a/b/logs/x.log"))
        self.assertTrue(Rule(1, "src/**/test_*.py", ("@a",)).matches("src/test_x.py"))
        self.assertTrue(Rule(1, "src/**/test_*.py", ("@a",)).matches("src/a/b/test_x.py"))
        self.assertTrue(Rule(1, "src/**", ("@a",)).matches("src/a/b.c"))

    def test_paths_are_normalized(self) -> None:
        self.assertTrue(Rule(1, "/src/", ("@a",)).matches("./src/x.py"))


class TestOwners(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@bad--name", "@-x", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @global\n*.js @js\n/web/ @web\n")
        self.assertEqual(resolve_owners(rules, "web/app.js"), ("@web",))
        self.assertEqual(resolve_owners(rules, "lib/app.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "README"), ("@global",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/web/ @web\n*.js @js\n")
        self.assertEqual(resolve_owners(rules, "web/app.js"), ("@js",))

    def test_rule_without_owners_unowns_path(self) -> None:
        rules = parse_codeowners("* @global\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_line_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @global\n*.py @py not_a_handle\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@global",))


class TestAudit(unittest.TestCase):
    def test_full_report(self) -> None:
        rules = parse_codeowners(
            "\n".join(
                [
                    "/src/ @core",  # 1: shadowed by line 2 for every src file
                    "/src/ @core @org/reviewers",  # 2
                    "*.md @docs",  # 3
                    "/legacy/ @old",  # 4: matches nothing
                    "*.cfg bad-handle",  # 5: invalid owner
                ]
            )
        )
        files = ["src/b.py", "./src/a.py", "README.md", "tools/run.sh", "setup.cfg"]
        report = audit_codeowners(rules, files)

        self.assertEqual(
            report.owners_by_file,
            {
                "README.md": ("@docs",),
                "setup.cfg": (),
                "src/a.py": ("@core", "@org/reviewers"),
                "src/b.py": ("@core", "@org/reviewers"),
                "tools/run.sh": (),
            },
        )
        self.assertEqual(report.unowned, ("setup.cfg", "tools/run.sh"))
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed", (2,)), DeadRule(rules[3], "no-match")),
        )
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "bad-handle"),))
        self.assertEqual(report.owner_file_counts, {"@core": 2, "@docs": 1, "@org/reviewers": 2})
        self.assertEqual(list(report.owner_file_counts), ["@core", "@docs", "@org/reviewers"])
        self.assertEqual(report.coverage_percent, 60.0)

    def test_report_is_independent_of_input_order(self) -> None:
        rules = parse_codeowners("* @a\n/x/ @b\n")
        files = ["x/1", "y/2", "x/3"]
        self.assertEqual(audit_codeowners(rules, files), audit_codeowners(rules, files[::-1]))

    def test_coverage_rounding_and_empty_inputs(self) -> None:
        rules = parse_codeowners("/a/ @a\n")
        report = audit_codeowners(rules, ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b/2", "c/3"))
        self.assertEqual(audit_codeowners([], []).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners([], ["f"]).unowned, ("f",))


if __name__ == "__main__":
    unittest.main()
