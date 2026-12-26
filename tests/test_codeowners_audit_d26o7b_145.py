import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d26o7b_145 import (
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_for(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
        self.assertEqual([r.line for r in rules], [4])

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_after_pattern_has_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules[0].owners, ())

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @docs\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(match_pattern(rules[0].pattern, "#notes"))

    def test_invalid_owner_tokens_are_reported(self) -> None:
        rules = parse_codeowners("*.md @docs not-an-owner\n")
        self.assertEqual(rules[0].invalid_owners, ("not-an-owner",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner("plainword"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @python\n"
        self.assertEqual(owners_for(content, "app.py"), ("@python",))

    def test_later_general_rule_overrides_earlier_specific_rule(self) -> None:
        content = "*.py @python\n* @everyone\n"
        self.assertEqual(owners_for(content, "app.py"), ("@everyone",))

    def test_directory_rule_overridden_by_later_nested_rule(self) -> None:
        content = "/src/ @src\n/src/gen/ @gen\n"
        self.assertEqual(owners_for(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_for(content, "src/gen/b.py"), ("@gen",))

    def test_invalid_rule_is_ignored_for_resolution(self) -> None:
        content = "* @team\n*.py @bad-owner-!!\n"
        self.assertEqual(owners_for(content, "a.py"), ("@team",))

    def test_rule_without_owners_unowns_matching_files(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_for(content, "vendor/lib.js"), ())
        self.assertEqual(owners_for(content, "app/main.js"), ("@team",))

    def test_leading_dot_slash_is_normalized(self) -> None:
        self.assertEqual(owners_for("/docs/ @docs\n", "./docs/a.md"), ("@docs",))

    def test_dot_directories_are_not_stripped(self) -> None:
        self.assertEqual(owners_for("/.github/ @ci\n", ".github/w.yml"), ("@ci",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("docs", "docs/a.md"))
        self.assertTrue(match_pattern("docs", "x/y/docs/a.md"))
        self.assertTrue(match_pattern("*.log", "x/y/build.log"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/docs", "docs/a.md"))
        self.assertFalse(match_pattern("/docs", "x/docs/a.md"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("apps/web", "apps/web/index.js"))
        self.assertFalse(match_pattern("apps/web", "x/apps/web/index.js"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out.bin"))
        self.assertTrue(match_pattern("build/", "a/build/out.bin"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("/docs/*", "docs/guide.md"))
        self.assertFalse(match_pattern("/docs/*", "docs/deep/guide.md"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("/src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_pattern("/src/*.py", "src/a.py"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "dir/file12.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("/apps/**", "apps/x/y/z.ts"))
        self.assertFalse(match_pattern("/apps/**", "other/apps/z.ts"))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.assertFalse(match_pattern("/", "a.py"))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.txt"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_partially_shadowed_rule_is_not_reported(self) -> None:
        audit = audit_codeowners("*.py @py\n/a.py @a\n", ["a.py", "b.py"])
        self.assertEqual(audit.issues, ())

    def test_nested_directory_shadowed_by_later_rule_is_reported(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_unmatched_rule_is_reported(self) -> None:
        audit = audit_codeowners("/missing/ @x\n*.py @py\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertFalse(audit.ok)

    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md", "./src/b.py"])
        self.assertEqual(audit.owned, ("src/a.py", "src/b.py"))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_fully_owned_repository_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.unowned, ())
        self.assertTrue(audit.ok)

    def test_no_owners_on_winning_rule_counts_as_unowned(self) -> None:
        audit = audit_codeowners("* @all\n/gen/\n", ["gen/x.py", "a.py"])
        self.assertEqual(audit.unowned, ("gen/x.py",))


class TestCoverageAndCounts(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n/src/ @bob @alice\n"
        paths = ["src/b.py", "src/a.py", "docs/x.md"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(
            audit.owner_counts,
            {"@alice": 2, "@bob": 2, "@zed": 1},
        )
        self.assertEqual(list(audit.owner_counts), ["@alice", "@bob", "@zed"])
        again = audit_codeowners(content, reversed(paths))
        self.assertEqual(audit.owner_counts, again.owner_counts)
        self.assertEqual(audit.owned, again.owned)

    def test_duplicate_paths_are_counted_once(self) -> None:
        audit = audit_codeowners("* @all\n", ["a.py", "./a.py", "a.py"])
        self.assertEqual(audit.total, 1)
        self.assertEqual(audit.owner_counts, {"@all": 1})

    def test_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "src/b.py", "README.md", "x.txt"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("/a/ @a\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
