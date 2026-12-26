import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d26o7a_172 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_pattern_leaves_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_token_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js #note bogus-token\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_in_file_decides_not_specificity(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_earlier_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_rule_is_skipped_so_earlier_rule_applies(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "a/b/c.js"))
        self.assertTrue(pattern_matches("docs", "x/docs"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/docs/", "docs/a.md"))
        self.assertFalse(pattern_matches("/docs/", "src/docs/a.md"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("build/logs", "build/logs/x.log"))
        self.assertFalse(pattern_matches("build/logs", "src/build/logs/x.log"))

    def test_unanchored_directory_matches_anywhere(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x/y.py"), ("@apps",))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))

    def test_directory_pattern_does_not_own_same_named_file(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_glob_wildcards_do_not_cross_slashes(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/build/x.md"), ())
        self.assertEqual(owners_of("/v?.txt @v\n", "v10.txt"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.py"), ("@s",))
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/x/y/b.txt"), ("@b",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles_accepted(self) -> None:
        for token in ("@octocat", "@a-b1", "@org/team-name", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles_rejected(self) -> None:
        for token in ("octocat", "@", "@-lead", "@trail-", "@org/", "@org/a/b", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(token), token)

    def test_rule_with_invalid_handle_reported_and_ignored(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertIn("bad, @org/", audit.issues[0].message)
        self.assertEqual(audit.owned, ("a.md",))
        self.assertEqual(audit.owner_counts, (("@ok", 1),))

    def test_invalid_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("* nobody\n", ["a"])
        self.assertEqual(audit.coverage, 0)
        self.assertEqual(audit.unowned, ("a",))


class TestShadowedDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_reported(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_rule_winning_for_some_path_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_duplicate_pattern_makes_earlier_rule_dead(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("/nothing/ @x\n", ["a.py"])
        self.assertEqual(audit.issues, ())


class TestUnownedFiles(unittest.TestCase):
    def test_unmatched_files_listed_as_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["a.py", "README.md", "vendor/c.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))
        self.assertFalse(audit.ok)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_codeowners("", ["a"])
        self.assertEqual(audit.unowned, ("a",))

    def test_paths_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "./a.py", "x\\a.py"])
        self.assertEqual(audit.owned, ("a.py", "x/a.py"))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../x")
        with self.assertRaises(ValueError):
            normalize_path("/abs/x")


class TestPerOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zed\n*.py @amy @zed\n/docs/ @amy\n"
        paths = ["b.py", "a.py", "docs/x.md", "c.txt", "d.txt"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(audit.owner_counts, (("@amy", 3), ("@zed", 4)))
        again = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_owner_with_no_files_is_absent_from_counts(self) -> None:
        audit = audit_codeowners("/vendor/ @v\n", ["a.py"])
        self.assertEqual(audit.owner_counts, ())

    def test_coverage_is_exact_fraction(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["a.py", "b.py", "vendor/c.py", "R.md"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, Fraction(1, 2))

    def test_coverage_percent_rounded(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_and_empty_coverage(self) -> None:
        full = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual((full.coverage_percent, full.ok), (100.0, True))
        empty = audit_codeowners("", [])
        self.assertEqual((empty.total, empty.coverage), (0, Fraction(1)))


if __name__ == "__main__":
    unittest.main()
