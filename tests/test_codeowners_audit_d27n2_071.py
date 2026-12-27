import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_071 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def kinds(content: str, paths: list[str]) -> list[tuple[int, str]]:
    return [(i.line, i.kind) for i in audit_codeowners(content, paths).issues]


class TestParseComments(unittest.TestCase):
    def test_skips_comment_and_blank_lines(self) -> None:
        rules = parse_codeowners("# leading comment\n\n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py-team",)),))

    def test_line_starting_with_hash_token_is_a_comment(self) -> None:
        self.assertEqual(parse_codeowners("#*.py @owner\n"), ())

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))

    def test_inline_comment_words_do_not_produce_invalid_owner_issue(self) -> None:
        content = "*.js @js-owner #This is an inline comment.\n"
        self.assertEqual(audit_codeowners(content, ["a.js"]).issues, ())

    def test_comment_after_pattern_only_leaves_rule_without_owners(self) -> None:
        rules = parse_codeowners("*.md #docs are unowned\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.md", ()),))

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_duplicate_owner_is_kept_once_in_rule(self) -> None:
        rules = parse_codeowners("* @a @a\n")
        self.assertEqual(rules, (CodeownersRule(1, "*", ("@a",)),))

    def test_duplicate_owner_counts_file_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["x.py", "y/z.py"])
        self.assertEqual(audit.owner_file_counts, (("@a", 2),))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/docs/ @late\n* @early\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@early",))
        content = "* @early\n/docs/ @late\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@late",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_line_with_invalid_owner_is_skipped_for_resolution(self) -> None:
        content = "* @default\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "docs/readme.md"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.log @ops\n", "a/b/c/run.log"), ("@ops",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build @ci\n", "build/out.bin"), ("@ci",))
        self.assertEqual(owners_of("/build @ci\n", "src/build/out.bin"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("docs/guide @d\n", "docs/guide"), ("@d",))
        self.assertEqual(owners_of("docs/guide @d\n", "x/docs/guide"), ())

    def test_unanchored_directory_matches_anywhere(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "app/logs/x.txt"), ("@ops",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/logs/ @ops\n", "app/logs/x.txt"), ())

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())

    def test_pattern_matches_directory_contents(self) -> None:
        self.assertEqual(owners_of("/docs @d\n", "docs/a/b.md"), ("@d",))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "/docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/build/guide.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/secrets @s\n", "a/b/secrets/x"), ("@s",))
        self.assertEqual(owners_of("/apps/** @a\n", "apps/x/y.txt"), ("@a",))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("/v?.txt @v\n", "v12.txt"), ())


class TestOwnerValidity(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        for token in ("@user", "@org/team", "dev@example.com", "@a-b", "@org/t.x"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_owner_forms(self) -> None:
        for token in ("user", "@-bad", "@bad-", "@", "@org/", "@a--b", "@" + "a" * 40):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_audit_reports_invalid_owner_handle(self) -> None:
        audit = audit_codeowners("*.py @ok notvalid\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "invalid-owner")])
        self.assertIn("notvalid", audit.issues[0].message)

    def test_invalid_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("*.py bad-owner\n", ["a.py"])
        self.assertEqual(audit.owned, ())
        self.assertEqual(audit.unowned, ("a.py",))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_shadowed(self) -> None:
        content = "*.py @a\n*.py @b\n"
        self.assertEqual(kinds(content, ["x.py", "y/z.py"]), [(1, "shadowed")])

    def test_rule_winning_for_some_path_is_not_shadowed(self) -> None:
        content = "* @a\n/docs/ @b\n"
        self.assertEqual(kinds(content, ["docs/x.md", "y.md"]), [])

    def test_shadowed_message_names_overriding_lines(self) -> None:
        audit = audit_codeowners("/x.py @a\n*.py @b\n", ["x.py"])
        self.assertEqual(audit.issues[0].kind, "shadowed")
        self.assertIn("2", audit.issues[0].message)

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        self.assertEqual(kinds("/gone/ @a\n", ["x.py"]), [])

    def test_rule_without_owners_that_is_overridden_is_shadowed(self) -> None:
        content = "*.py\n*.py @b\n"
        self.assertEqual(kinds(content, ["x.py"]), [(1, "shadowed")])

    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_paths_are_deduplicated_and_sorted(self) -> None:
        audit = audit_codeowners("* @a\n", ["b.py", "a.py", "b.py"])
        self.assertEqual(audit.owned, ("a.py", "b.py"))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../escape.py"])
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["/abs/path.py"])


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_by_owner(self) -> None:
        content = "* @zed\n*.py @amy\n"
        audit = audit_codeowners(content, ["a.py", "b.py", "c.md"])
        self.assertEqual(audit.owner_file_counts, (("@amy", 2), ("@zed", 1)))

    def test_counts_are_independent_of_input_order(self) -> None:
        content = "* @a\n/x/ @b\n"
        one = audit_codeowners(content, ["x/1", "y", "z"])
        two = audit_codeowners(content, ["z", "x/1", "y"])
        self.assertEqual(one.owner_file_counts, two.owner_file_counts)
        self.assertEqual(one.owner_file_counts, (("@a", 2), ("@b", 1)))

    def test_unowned_files_do_not_count_for_any_owner(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src/a", "docs/b"])
        self.assertEqual(audit.owner_file_counts, (("@s", 1),))

    def test_exact_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("/a/ @x\n", ["a/1", "a/2", "b/1"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @x\n", ["a", "b/c"])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @x\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.owner_file_counts, ())


if __name__ == "__main__":
    unittest.main()
