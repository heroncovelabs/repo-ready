import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9b_009 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_right_after_pattern_yields_no_owners(self) -> None:
        # Tokens after "#" (even "@owner") are comment text, neither valid nor invalid.
        rules = parse_codeowners("*.js #note @js-owner not-an-owner\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #bad!owner here\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_later_rule_overrides_earlier_even_when_less_specific(self) -> None:
        content = "/src/app.py @specific\n* @catch-all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@catch-all",))

    def test_winning_rule_with_no_owners_leaves_path_unowned(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_invalid_rule_is_skipped_for_resolution(self) -> None:
        content = "* @default\n*.py @bad-owner!\n"
        self.assertEqual(owners_of(content, "tool.py"), ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "build @builders\n"
        self.assertEqual(owners_of(content, "build"), ("@builders",))
        self.assertEqual(owners_of(content, "a/b/build/out.txt"), ("@builders",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/build @root-builders\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@root-builders",))
        self.assertEqual(owners_of(content, "a/build/out.txt"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        content = "docs/guide.md @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "x/docs/guide.md"), ())

    def test_trailing_slash_matches_directories_at_any_depth(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "srv/logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "logs"), ())  # a file named logs is not a directory

    def test_directory_pattern_with_final_star_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/deep/index.md"), ())

    def test_star_and_question_do_not_cross_slash(self) -> None:
        content = "/*.md @root-md\n/a?c @abc\n"
        self.assertEqual(owners_of(content, "README.md"), ("@root-md",))
        self.assertEqual(owners_of(content, "x/README.md"), ())
        self.assertEqual(owners_of(content, "abc"), ("@abc",))
        self.assertEqual(owners_of(content, "a/c"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "**/secrets/** @sec\n"
        self.assertEqual(owners_of(content, "secrets/key"), ("@sec",))
        self.assertEqual(owners_of(content, "a/b/secrets/c/key"), ("@sec",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (1, "shadowed"))
        self.assertIn("line(s) 2", issue.message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "/src/ @src\n/src/gen/ @gen\n"
        audit = audit_codeowners(content, ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("/nothing/ @x\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_is_reported_not_shadowed(self) -> None:
        content = "*.py @bad!owner\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "invalid-owner")])


class TestInvalidOwners(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@my-org", "@org/team-name", "@org/team.x_y", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@" + "a" * 40, "@org/", "@", "no-at.example"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_invalid_owner_is_reported_with_line_and_token(self) -> None:
        audit = audit_codeowners("# c\n*.py @ok @not-valid-\n", ["a.py"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual(audit.issues[0].line, 2)
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertIn("@not-valid-", audit.issues[0].message)


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed_sorted_and_deduplicated(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["z.txt", "src/a.py", "a.txt", "z.txt"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("a.txt", "z.txt"))
        self.assertFalse(audit.ok)

    def test_no_rules_means_everything_unowned(self) -> None:
        audit = audit_codeowners("", ["a.py"])
        self.assertEqual(audit.unowned, ("a.py",))
        self.assertEqual(audit.coverage, Fraction(0))

    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta\n*.py @alpha @beta\n/docs/ @alpha\n"
        paths = ["b.py", "a.md", "docs/x.py", "docs/y.md", "c.py"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(audit.owner_counts, (("@alpha", 4), ("@beta", 2), ("@zeta", 1)))
        again = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(again.owner_counts, audit.owner_counts)

    def test_owner_counts_exclude_unowned_files(self) -> None:
        content = "*.py @py\n/vendor/ @v\n/vendor/ \n"
        audit = audit_codeowners(content, ["a.py", "vendor/b.c", "c.txt"])
        self.assertEqual(audit.owner_counts, (("@py", 1),))
        self.assertEqual(audit.unowned, ("c.txt", "vendor/b.c"))

    def test_coverage_is_exact_fraction_and_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.txt", "d.txt"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_is_one_when_no_tracked_files(self) -> None:
        audit = audit_codeowners("* @x\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_coverage_percent_is_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
