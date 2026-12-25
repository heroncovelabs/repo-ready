import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o2_045 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (Rule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_pattern_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #@js-owner\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))
        self.assertEqual(owners_of("* @all\n*.js #@js-owner\n", "a.js"), ())

    def test_words_after_inline_comment_are_ignored_even_if_invalid(self) -> None:
        rules = parse_codeowners("*.js @a # not-an-owner @b\n")
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_a_literal_pattern(self) -> None:
        self.assertEqual(parse_codeowners("\\#notes @me\n"), (Rule(1, "\\#notes", ("@me",)),))
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_tokens_are_kept_verbatim_for_auditing(self) -> None:
        rules = parse_codeowners("* @ok nobody @org/\n")
        self.assertEqual(rules[0].owners, ("@ok", "nobody", "@org/"))
        self.assertEqual(rules[0].invalid_owners, ("nobody", "@org/"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_one(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/app.js"), ("@default",))

    def test_empty_owner_rule_overrides_earlier_owners(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_line_is_skipped_during_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "c.js"), ("@js",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of("/docs/ @docs\n", "src/docs/b.md"), ())

    def test_directory_name_without_slash_matches_anywhere(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x/y.py"), ("@apps",))

    def test_inner_slash_anchors_pattern(self) -> None:
        self.assertEqual(owners_of("build/logs @l\n", "build/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("build/logs @l\n", "src/build/logs/x.log"), ())

    def test_anchored_prefix_respects_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/start.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/build/t.md"), ())

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("/v?.txt @v\n", "v10.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("**/logs @l\n", "catalogs/a"), ())

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b.py"), ("@s",))
        self.assertEqual(owners_of("/src/** @s\n", "lib/src/b.py"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/b.txt"), ("@b",))
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/x/y/b.txt"), ("@b",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_with_invalid_owner_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* nobody\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])

    def test_invalid_owner_tokens_are_reported(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertIn("bad, @org/", audit.issues[0].message)

    def test_inline_comment_does_not_produce_invalid_owner_issue(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owner_counts, (("@js-owner", 1),))

    def test_owner_syntax(self) -> None:
        for token in ("@octocat", "@org/team-name", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("octocat", "@", "@-lead", "@org/", "@org/a/b", "user@host"):
            self.assertFalse(is_valid_owner(token), token)


class TestUnownedFiles(unittest.TestCase):
    def test_unmatched_paths_are_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["main.go", "a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("main.go",))
        self.assertFalse(audit.ok)

    def test_path_under_empty_owner_rule_is_unowned(self) -> None:
        audit = audit_codeowners("* @all\n/vendor/\n", ["vendor/x.c", "src/y.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))

    def test_invalid_rule_does_not_grant_ownership(self) -> None:
        audit = audit_codeowners("* nobody\n", ["a"])
        self.assertEqual(audit.unowned, ("a",))
        self.assertEqual(audit.coverage, 0)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "./a.py", "b\\c.py", "b/c.py"])
        self.assertEqual(audit.owned, ("a.py", "b/c.py"))

    def test_paths_outside_repository_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../x")
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["/abs/x"])


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_owner_counts_are_per_owner_and_sorted(self) -> None:
        content = "* @zed\n*.py @amy @zed\n"
        audit = audit_codeowners(content, ["b.txt", "a.py", "c.py"])
        self.assertEqual(audit.owner_counts, (("@amy", 2), ("@zed", 3)))

    def test_owner_counts_are_deterministic_regardless_of_input_order(self) -> None:
        content = "*.py @p\n*.md @d\n"
        first = audit_codeowners(content, ["a.py", "b.md", "c.py"])
        second = audit_codeowners(content, ["c.py", "b.md", "a.py"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owner_counts, (("@d", 1), ("@p", 2)))

    def test_coverage_is_exact_fraction_and_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["a.py", "b.py", "vendor/c.py", "R.md"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_thirds_are_exact(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.coverage, 1)
        self.assertTrue(audit.ok)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual((audit.total, audit.coverage), (0, Fraction(1)))


if __name__ == "__main__":
    unittest.main()
