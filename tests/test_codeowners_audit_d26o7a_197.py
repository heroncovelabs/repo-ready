import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d26o7a_197 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestCommentsAndParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_directly_after_pattern_leaves_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))

    def test_comment_token_hides_later_tokens_even_when_invalid(self) -> None:
        rules = parse_codeowners("*.js @owner # not-an-owner @other\n")
        self.assertEqual(rules[0].owners, ("@owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_comment_hash_inside_owner_token_is_invalid_not_comment(self) -> None:
        rules = parse_codeowners("*.js @owner#note\n")
        self.assertEqual(rules[0].invalid_owners, ("@owner#note",))

    def test_inline_comment_rule_still_applies_owners(self) -> None:
        content = "* @default\n*.js @js-owner #inline note\n"
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js-owner",))


class TestGlobsAndDirectoryPrefixes(unittest.TestCase):
    def test_extension_glob_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "pkg/sub/mod.py"), ("@py",))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "docs/a/b/c.md"), ("@docs",))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/deep/guide.md"), ())

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        content = "file?.txt @q\n"
        self.assertEqual(owners_of(content, "file1.txt"), ("@q",))
        self.assertEqual(owners_of(content, "file12.txt"), ())
        self.assertEqual(owners_of(content, "file/.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        self.assertEqual(owners_of("**/logs/ @ops\n", "a/b/logs/x.txt"), ("@ops",))

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        content = "build/** @build\n"
        self.assertEqual(owners_of(content, "build/out/x.o"), ("@build",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        content = "src/**/test.py @t\n"
        self.assertEqual(owners_of(content, "src/test.py"), ("@t",))
        self.assertEqual(owners_of(content, "src/a/b/test.py"), ("@t",))

    def test_bare_double_star_matches_every_file(self) -> None:
        self.assertEqual(owners_of("** @all\n", "x/y/z.txt"), ("@all",))


class TestAnchoredVersusUnanchored(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("config @cfg\n", "a/b/config"), ("@cfg",))

    def test_anchored_name_with_leading_slash_matches_only_at_root(self) -> None:
        content = "/config @cfg\n"
        self.assertEqual(owners_of(content, "config"), ("@cfg",))
        self.assertEqual(owners_of(content, "a/config"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/v1.md"), ("@api",))
        self.assertEqual(owners_of(content, "other/docs/api/v1.md"), ())

    def test_unanchored_directory_matches_anywhere(self) -> None:
        self.assertEqual(owners_of("vendor/ @v\n", "a/vendor/x.c"), ("@v",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/vendor/ @v\n", "a/vendor/x.c"), ())

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("docs/ @d\n", "docs"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_specific_rule_does_not_beat_later_general_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_line_is_ignored_for_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        for token in ("@octocat", "@my-team", "@org/docs-team", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_owner_forms(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@", "@org/", "not-an-email", "@" + "a" * 40):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))


class TestAuditUnownedDeadAndInvalid(unittest.TestCase):
    def test_unowned_paths_are_reported(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "README.md", "src/b.txt"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "src/b.txt"))
        self.assertFalse(audit.ok)

    def test_cleared_ownership_path_is_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/x.c", "main.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("main.c",))

    def test_rule_overridden_for_every_match_is_shadowed(self) -> None:
        audit = audit_codeowners("*.js @a\n*.js @b\n", ["x.js"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues],
            [(1, "shadowed")],
        )
        self.assertIn("2", audit.issues[0].message)

    def test_rule_winning_for_some_path_is_not_dead(self) -> None:
        audit = audit_codeowners("* @default\n/web/ @web\n", ["web/x.js", "lib/y.js"])
        self.assertEqual(audit.issues, ())

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a.txt @x\n/a.txt @y\n", ["a.txt"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_handle_is_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @bad-\n", ["README.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("README.md",))

    def test_invalid_owner_rule_does_not_shadow_or_grant_coverage(self) -> None:
        audit = audit_codeowners("* @ok\n*.md nope\n", ["README.md"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.owned, ("README.md",))

    def test_clean_fully_owned_audit_is_ok(self) -> None:
        self.assertTrue(audit_codeowners("* @all\n", ["a", "b/c"]).ok)

    def test_paths_are_deduplicated_and_normalized(self) -> None:
        audit = audit_codeowners("* @all\n", ["b.txt", "./a.txt", "a.txt", "dir\\c.txt"])
        self.assertEqual(audit.owned, ("a.txt", "b.txt", "dir/c.txt"))

    def test_paths_escaping_repository_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../outside")
        with self.assertRaises(ValueError):
            normalize_path("/abs/path")


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_exact_and_sorted(self) -> None:
        content = "* @default\n*.js @js @web\n/web/ @web\n"
        audit = audit_codeowners(content, ["a.js", "web/b.js", "c.md", "d.md"])
        self.assertEqual(audit.owner_counts, {"@default": 2, "@js": 1, "@web": 2})
        self.assertEqual(list(audit.owner_counts), ["@default", "@js", "@web"])

    def test_unowned_files_do_not_count_for_any_owner(self) -> None:
        audit = audit_codeowners("/vendor/\n*.py @py\n", ["vendor/a.c", "b.py"])
        self.assertEqual(audit.owner_counts, {"@py": 1})

    def test_counts_are_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a @b\n"
        first = audit_codeowners(content, ["x", "y", "z"])
        second = audit_codeowners(content, ["z", "x", "y"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owned, second.owned)
        self.assertEqual(first.owner_counts, {"@a": 3, "@b": 3})

    def test_coverage_fraction_and_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_percentage_is_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, {})
        self.assertTrue(audit.ok)


if __name__ == "__main__":
    unittest.main()
