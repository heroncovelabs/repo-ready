import unittest

from repo_ready.codeowners_audit_d26o7a_145 import (
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_directly_after_pattern_yields_no_owner(self) -> None:
        rules = parse_codeowners("*.js #no owner here @someone\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #bad-token! @@\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owner_counts, (("@js-owner", 1),))

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_later_rule_is_skipped_so_earlier_rule_applies(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestAnchoredVersusUnanchored(unittest.TestCase):
    def test_bare_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "c.jsx"), ())

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_unanchored_directory_matches_anywhere(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x/y.py"), ("@apps",))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))


class TestGlobs(unittest.TestCase):
    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/build/trouble.md"), ())

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("/v?.txt @v\n", "v10.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("**/logs @l\n", "catalogs/a"), ())

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        self.assertEqual(owners_of("/src/** @s\n", "src/a/b/c.py"), ("@s",))
        self.assertEqual(owners_of("/src/** @s\n", "lib/src/c.py"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/b.txt"), ("@b",))
        self.assertEqual(owners_of("a/**/b.txt @b\n", "a/x/y/b.txt"), ("@b",))


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_reported_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed-rule")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed-rule")])

    def test_rule_winning_for_some_path_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("/nothing/ @x\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_reported_once_and_not_as_shadowed(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])


class TestInvalidOwners(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        for token in ("@octocat", "@a-b1", "@org/team-name", "@org/team_x.y", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owner_forms(self) -> None:
        for token in ("octocat", "@", "@-lead", "@trail-", "@dou--ble", "@org/", "@org/a/b",
                      "@" + "a" * 40, "user@", "user@host", "@user@example.com"):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_each_invalid_rule_with_bad_tokens(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual((audit.issues[0].line, audit.issues[0].kind), (2, "invalid-owner"))
        self.assertIn("bad, @org/", audit.issues[0].message)

    def test_invalid_owner_grants_no_coverage(self) -> None:
        audit = audit_codeowners("* nobody\n", ["a"])
        self.assertEqual(audit.unowned, ("a",))
        self.assertEqual(audit.coverage_percent, 0.0)


class TestUnownedFiles(unittest.TestCase):
    def test_unmatched_files_are_listed_as_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n",
                                 ["a.py", "README.md", "vendor/c.py", "./a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))
        self.assertFalse(audit.ok)

    def test_paths_are_deduplicated_and_sorted(self) -> None:
        audit = audit_codeowners("", ["b", "a", "./a", "a"])
        self.assertEqual(audit.unowned, ("a", "b"))

    def test_paths_outside_repository_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../x"])
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["/abs/x"])


class TestCoverageAndOwnerCounts(unittest.TestCase):
    def test_coverage_percent_is_exact_share_rounded(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_empty_repository_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual((audit.total, audit.coverage_percent), (0, 100.0))

    def test_owner_counts_are_per_owner_and_sorted(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n/docs/ @alpha\n"
        audit = audit_codeowners(content, ["x.py", "y.md", "docs/z.py", "docs/q.md"])
        self.assertEqual(audit.owner_counts, (("@alpha", 3), ("@beta", 1), ("@zeta", 1)))

    def test_owner_counts_ignore_unowned_files(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["vendor/a.py", "b.py", "b.md"])
        self.assertEqual(audit.unowned, ("b.md", "vendor/a.py"))
        self.assertEqual(audit.owner_counts, (("@py", 1),))

    def test_owner_counts_are_deterministic_across_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_codeowners(content, ["x.py", "y.txt", "z.py"])
        second = audit_codeowners(content, ["z.py", "y.txt", "x.py"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owner_counts, (("@a", 1), ("@b", 2)))


if __name__ == "__main__":
    unittest.main()
