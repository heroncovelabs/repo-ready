import unittest

from repo_ready.codeowners_audit_d24e1_203 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_line_numbers(self) -> None:
        rules = parse_codeowners(
            "\ufeff# heading\n\n*.py @py @py  # trailing @nobody\n"
            "  docs/ @org/docs dev@example.com\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "/empty", ()),
            ),
        )

    def test_escaped_space_belongs_to_pattern(self) -> None:
        self.assertEqual(owners_of("/my\\ file.txt @me\n", "my file.txt"), ("@me",))


class TestMatching(unittest.TestCase):
    def assert_matches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        rule = OwnerRule(1, pattern, ("@x",))
        for path in matching:
            self.assertTrue(rule.matches(path), f"{pattern} should match {path}")
        for path in other:
            self.assertFalse(rule.matches(path), f"{pattern} should not match {path}")

    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.assert_matches("*", ["a", "a/b/c"], [])
        self.assert_matches("*.js", ["a.js", "x/y/a.js"], ["a.jsx", "a.JS"])
        self.assert_matches("apps/", ["apps/a", "x/apps/y/z"], ["apps", "myapps/a"])
        self.assert_matches("Makefile", ["Makefile", "x/Makefile"], ["Makefile.in"])

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.assert_matches("/docs/", ["docs/a", "docs/a/b"], ["docs", "x/docs/a"])
        self.assert_matches("/doc", ["doc", "doc/a"], ["docs/a", "x/doc"])
        self.assert_matches("build/logs", ["build/logs/a"], ["x/build/logs/a"])
        self.assert_matches("/*.md", ["a.md"], ["x/a.md"])

    def test_final_star_segment_matches_direct_children_only(self) -> None:
        self.assert_matches("docs/*", ["docs/a"], ["docs/a/b", "x/docs/a"])
        self.assert_matches("/*", ["a"], ["a/b"])
        self.assert_matches("/apps/*/", ["apps/a/b", "apps/a/b/c"], ["apps/a"])

    def test_double_star_spans_directories(self) -> None:
        self.assert_matches("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.assert_matches("/src/**", ["src/a", "src/a/b"], ["src", "x/src/a"])
        self.assert_matches("a/**/b", ["a/b", "a/x/b", "a/x/y/b"], ["a/xb", "b"])
        self.assert_matches("/**", ["a", "a/b"], [])

    def test_question_mark_and_literal_characters(self) -> None:
        self.assert_matches("/v?.txt", ["v1.txt"], ["v10.txt", "v/.txt", "v1xtxt"])
        self.assert_matches("a\\*", ["a*"], ["ab"])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(
            resolve_owners(parse_codeowners(content), ["web/a.js", "lib/a.js", "README"]),
            {"README": ("@default",), "lib/a.js": ("@js",), "web/a.js": ("@web",)},
        )

    def test_broad_later_rule_beats_specific_earlier_rule(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/a.js"), ("@default",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/a.c"), ())

    def test_line_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md @docs bad\n", "a.md"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_counts_and_percentage(self) -> None:
        content = "*.py @py @org/core\n/vendor/\n/docs/ @docs\n/src/ @org/core\n"
        paths = ["vendor/c.py", "src/a.py", "b.py", "README.md", "./b.py", "c.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(report.unowned, ("README.md", "vendor/c.py"))
        self.assertEqual(report.owner_counts, (("@docs", 0), ("@org/core", 3), ("@py", 2)))
        self.assertEqual((report.owned_files, report.total_files), (3, 5))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report.unmatched_rules, (OwnerRule(3, "/docs/", ("@docs",)),))
        self.assertEqual(report, audit_coverage(content, reversed(paths)))

    def test_percentage_is_rounded(self) -> None:
        self.assertEqual(audit_coverage("/a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)

    def test_rounding_never_hides_an_unowned_or_owned_file(self) -> None:
        paths = [f"src/{number}" for number in range(30000)] + ["other"]
        self.assertEqual(audit_coverage("/src/ @x\n", paths).coverage_percent, 99.99)
        self.assertEqual(audit_coverage("/other @x\n", paths).coverage_percent, 0.01)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)

    def test_empty_codeowners_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing\n", ["b", "a"])
        self.assertEqual(report.unowned, ("a", "b"))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_dead_rule_lists_every_overriding_line(self) -> None:
        report = audit_coverage(
            "*.py @py\n/src/ @src\n/lib/ @lib\n", ["src/a.py", "lib/b.py", "lib/c.txt"]
        )
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", (2, 3)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())

    def test_dead_rules_without_matching_files(self) -> None:
        report = audit_coverage("/a/ @x\n/b/ @y\n/a/ @z\n", ["c"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/a/", (3,)),))
        self.assertEqual([rule.line for rule in report.unmatched_rules], [2, 3])
        report = audit_coverage("/a/ @x\n* @all\n", ["c"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/a/", (2,)),))

    def test_invalid_owners_are_reported_and_do_not_shadow(self) -> None:
        report = audit_coverage("* @ok\n* @docs bad @org/\n", ["a"])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(2, "*", "bad"), InvalidOwner(2, "*", "@org/"))
        )
        self.assertEqual(report.owner_counts, (("@ok", 1),))
        self.assertEqual(report.dead_rules, ())

    def test_unsupported_patterns_are_reported_and_skipped(self) -> None:
        report = audit_coverage("!a @x\n[ab] @x\n\\#a @x\n/ @x\n", ["a", "#a", "!a"])
        self.assertEqual([rule.line for rule in report.unsupported_rules], [1, 2, 3, 4])
        self.assertEqual(report.unowned, ("!a", "#a", "a"))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../x"])


if __name__ == "__main__":
    unittest.main()
