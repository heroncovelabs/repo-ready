import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o6b_009 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owner_map,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owner_map(parse_codeowners(content), [path])[path]


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (Rule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_token_ends_owner_list(self) -> None:
        rules = parse_codeowners("*.js @a #note @b dev@example.com\n")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_comment_directly_after_pattern_leaves_rule_ownerless(self) -> None:
        rules = parse_codeowners("*.js # note @not-an-owner\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_does_not_make_owner_invalid_in_audit(self) -> None:
        report = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.owners_by_path["a.js"], ("@js-owner",))

    def test_escaped_hash_pattern_is_literal_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPatternAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("docs", "docs/a.md"))
        self.assertTrue(match_pattern("docs", "x/y/docs/a.md"))
        self.assertTrue(match_pattern("*.log", "build/x/run.log"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/docs", "docs/a.md"))
        self.assertFalse(match_pattern("/docs", "x/docs/a.md"))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        self.assertTrue(match_pattern("apps/web", "apps/web/index.ts"))
        self.assertFalse(match_pattern("apps/web", "x/apps/web/index.ts"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out.bin"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.bin"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("a/**/z.md", "a/z.md"))
        self.assertTrue(match_pattern("a/**/z.md", "a/b/c/z.md"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "d/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "d/file12.txt"))

    def test_anchored_rule_does_not_own_unrelated_path(self) -> None:
        self.assertEqual(owners_of("/src/ @core\n", "lib/src/x.py"), ())
        self.assertEqual(owners_of("/src/ @core\n", "src/x.py"), ("@core",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_reordering_changes_winner(self) -> None:
        self.assertEqual(owners_of("*.js @js\n* @default\n", "a.js"), ("@default",))

    def test_later_ownerless_rule_unowns_path(self) -> None:
        self.assertEqual(owners_of("* @team\nvendor/\n", "vendor/x.c"), ())

    def test_invalid_owner_rule_is_skipped_during_resolution(self) -> None:
        content = "* @team\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))

    def test_invalid_owner_rule_is_reported(self) -> None:
        report = audit_codeowners("*.py bad_owner\n", ["a.py"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])
        self.assertEqual(report.issues[0].line, 1)


class TestOwnerValidation(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))

    def test_rejects_malformed_handles(self) -> None:
        for token in ["@", "@-bad", "@bad-", "@org/", "no-at", "@a/b/c", "a@b"]:
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_rejects_overlong_username(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestAuditUnownedAndDeadRules(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        report = audit_codeowners("/src/ @core\n", ["src/a.py", "docs/b.md", "src/a.py"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("docs/b.md",))
        self.assertFalse(report.ok)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_codeowners("", ["a", "b/c"])
        self.assertEqual(report.unowned, ("a", "b/c"))
        self.assertEqual(report.owner_counts, {})

    def test_shadowed_rule_is_reported_as_dead(self) -> None:
        content = "*.py @early\n*.py @late\n"
        report = audit_codeowners(content, ["a.py", "pkg/b.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", report.issues[0].message)

    def test_rule_that_wins_something_is_not_shadowed(self) -> None:
        content = "* @default\n*.py @late\n"
        report = audit_codeowners(content, ["a.py", "README.md"])
        self.assertEqual(report.issues, ())
        self.assertTrue(report.ok)

    def test_shadowed_by_ownerless_rule_is_reported(self) -> None:
        report = audit_codeowners("/x/ @x\n/x/ \n", ["x/a"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])

    def test_invalid_owner_rule_is_not_also_reported_as_shadowed(self) -> None:
        report = audit_codeowners("*.py bad\n*.py @late\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "invalid-owner")])

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        report = audit_codeowners("* @a\n", ["./x\\y.txt", "x/y.txt"])
        self.assertEqual(report.owned, ("x/y.txt",))
        self.assertEqual(normalize_path("./a/./b"), "a/b")

    def test_escaping_or_absolute_paths_are_rejected(self) -> None:
        for bad in ["/abs/a", "../a", "", "./"]:
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    audit_codeowners("* @a\n", [bad])


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta\n/docs/ @alpha @beta\n*.md @alpha\n"
        paths = ["src/a.py", "docs/x.txt", "docs/y.md", "README.md"]
        report = audit_codeowners(content, paths)
        self.assertEqual(list(report.owner_counts), ["@alpha", "@beta", "@zeta"])
        self.assertEqual(
            dict(report.owner_counts), {"@alpha": 3, "@beta": 1, "@zeta": 1}
        )
        again = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(report.owner_counts, again.owner_counts)
        self.assertEqual(report.owned, again.owned)

    def test_coverage_fraction_and_percent(self) -> None:
        report = audit_codeowners("/src/ @core\n", ["src/a", "src/b", "docs/c", "d"])
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage, Fraction(1, 2))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_rounded_percentage(self) -> None:
        report = audit_codeowners("/a/ @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_repository_is_fully_covered(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.coverage, Fraction(1))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)


if __name__ == "__main__":
    unittest.main()
