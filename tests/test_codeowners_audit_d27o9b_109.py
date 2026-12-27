import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9b_109 import (
    audit,
    is_valid_owner,
    normalize_path,
    owners_for,
    parse_rules,
    winning_rule,
)


class ParseTests(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self):
        rules = parse_rules("# header\n\n   \n# another\n*.py @dev\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(5, "*.py")])

    def test_inline_comment_is_not_an_owner(self):
        (rule,) = parse_rules("*.js @js-owner #This is an inline comment.")
        self.assertEqual(rule.owners, ("@js-owner",))
        self.assertEqual(rule.invalid_owners, ())

    def test_inline_comment_produces_no_invalid_owner(self):
        (rule,) = parse_rules("*.js #not-an-owner @ok-owner")
        self.assertEqual(rule.owners, ())
        self.assertTrue(rule.is_valid)

    def test_inline_comment_after_pattern_only_has_no_owners(self):
        (rule,) = parse_rules("docs/ # nobody owns this")
        self.assertEqual(rule.owners, ())

    def test_escaped_hash_pattern_is_kept(self):
        (rule,) = parse_rules(r"\#literal @dev")
        self.assertEqual(rule.pattern, r"\#literal")
        self.assertEqual(rule.owners, ("@dev",))


class OwnerValidationTests(unittest.TestCase):
    def test_user_team_and_email_are_valid(self):
        for token in ("@octocat", "@my-org/core-team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_malformed_handles_are_invalid(self):
        for token in ("octocat", "@-bad", "@bad-", "@org/", "not an email@", "@a" * 30):
            self.assertFalse(is_valid_owner(token), token)

    def test_invalid_owner_reported_and_rule_ignored(self):
        report = audit("*.py @good\n*.py notanowner\n", ["a.py"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])
        self.assertEqual(report.issues[0].line, 2)
        self.assertEqual(owners_for(report.rules, "a.py"), ("@good",))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self):
        rules = parse_rules("* @a\n*.py @b\nsrc/*.py @c\n")
        self.assertEqual(owners_for(rules, "src/x.py"), ("@c",))
        self.assertEqual(owners_for(rules, "x.py"), ("@b",))
        self.assertEqual(owners_for(rules, "README.md"), ("@a",))
        self.assertEqual(winning_rule(rules, "src/x.py").line, 3)

    def test_later_rule_overrides_earlier_directory_rule(self):
        rules = parse_rules("/docs/ @docs-team\n/docs/api.md @api-owner\n")
        self.assertEqual(owners_for(rules, "docs/api.md"), ("@api-owner",))
        self.assertEqual(owners_for(rules, "docs/guide.md"), ("@docs-team",))

    def test_rule_with_no_owners_unowns_matching_paths(self):
        rules = parse_rules("* @a\nvendor/\n")
        self.assertEqual(owners_for(rules, "vendor/lib.c"), ())
        self.assertEqual(owners_for(rules, "src/main.c"), ("@a",))


class AnchoringTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self):
        rules = parse_rules("build @builders\n")
        self.assertEqual(owners_for(rules, "build"), ("@builders",))
        self.assertEqual(owners_for(rules, "a/b/build/out.o"), ("@builders",))
        self.assertEqual(owners_for(rules, "a/build.txt"), ())

    def test_anchored_pattern_matches_only_at_root(self):
        rules = parse_rules("/build @root-owner\n")
        self.assertEqual(owners_for(rules, "build/out.o"), ("@root-owner",))
        self.assertEqual(owners_for(rules, "a/build/out.o"), ())

    def test_pattern_with_inner_slash_is_anchored(self):
        rules = parse_rules("docs/api @api\n")
        self.assertEqual(owners_for(rules, "docs/api/v1.md"), ("@api",))
        self.assertEqual(owners_for(rules, "x/docs/api/v1.md"), ())

    def test_trailing_slash_is_directory_only(self):
        rules = parse_rules("tools/ @tools\n")
        self.assertEqual(owners_for(rules, "tools/run.sh"), ("@tools",))
        self.assertEqual(owners_for(rules, "tools"), ())
        self.assertEqual(owners_for(rules, "x/tools/run.sh"), ("@tools",))

    def test_glob_star_and_question_do_not_cross_slash(self):
        rules = parse_rules("src/*.py @py\nfile?.txt @q\n")
        self.assertEqual(owners_for(rules, "src/a.py"), ("@py",))
        self.assertEqual(owners_for(rules, "src/sub/a.py"), ())
        self.assertEqual(owners_for(rules, "file1.txt"), ("@q",))
        self.assertEqual(owners_for(rules, "file12.txt"), ())

    def test_double_star_spans_directories(self):
        rules = parse_rules("**/logs/** @ops\n")
        self.assertEqual(owners_for(rules, "logs/a.txt"), ("@ops",))
        self.assertEqual(owners_for(rules, "x/y/logs/z/a.txt"), ("@ops",))


class DeadRuleTests(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self):
        report = audit("*.py @a\n*.py @b\n", ["x.py", "y/z.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_file_is_dead(self):
        report = audit("*.rs @rust\n*.py @py\n", ["x.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "dead")])

    def test_partially_overridden_rule_is_not_reported(self):
        report = audit("*.py @a\n/x.py @b\n", ["x.py", "y/z.py"])
        self.assertEqual(report.issues, ())

    def test_direct_child_glob_does_not_match_deeper_files(self):
        report = audit("docs/* @docs\n", ["docs/a/b.md"])
        self.assertEqual([i.kind for i in report.issues], ["dead"])


class CoverageTests(unittest.TestCase):
    def test_unowned_files_are_listed(self):
        report = audit("/src/ @src\n", ["src/a.py", "README.md", "src/a.py"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("README.md",))
        self.assertFalse(report.ok)

    def test_per_owner_counts_are_deterministic(self):
        report = audit(
            "* @zed\n*.py @amy @team/core\n/docs/ @amy\n",
            ["b.py", "a.py", "docs/x.md", "README.md", "c.txt"],
        )
        self.assertEqual(
            report.owner_counts,
            (("@amy", 3), ("@team/core", 2), ("@zed", 2)),
        )

    def test_coverage_percentage(self):
        report = audit("*.py @a\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(report.coverage, Fraction(1, 2))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_rounded_and_full_when_empty(self):
        report = audit("*.py @a\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit("*.py @a\n", []).coverage_percent, 100.0)

    def test_paths_are_normalized_and_deduplicated(self):
        report = audit("*.py @a\n", ["./dir/a.py", "dir\\a.py", "dir/a.py"])
        self.assertEqual(report.owned, ("dir/a.py",))
        self.assertEqual(report.total, 1)

    def test_escaping_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            normalize_path("../outside.py")
        with self.assertRaises(ValueError):
            audit("* @a\n", ["/abs/path.py"])


if __name__ == "__main__":
    unittest.main()
