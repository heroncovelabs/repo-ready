import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_119 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_skips_comment_and_blank_lines(self) -> None:
        rules = parse_codeowners("# leading\n\n*.py @py  # trailing\n/x @x\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/x", ("@x",)),
            ),
        )

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/ #no owners here\n")
        self.assertEqual(rules[1].owners, ())
        self.assertEqual(owners_of("* @default\n/vendor/ #none\n", "vendor/a.c"), ())

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_duplicate_owner_is_kept_once(self) -> None:
        rules = parse_codeowners("* @a @a\n")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_duplicate_owner_counts_each_file_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["x.py", "y/z.py"])
        self.assertEqual(audit.owner_counts, (("@a", 2),))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_rule_is_skipped_in_precedence(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x/y.py"), ("@apps",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_anchored_file_pattern_does_not_match_nested_name(self) -> None:
        self.assertEqual(owners_of("/Makefile @build\n", "sub/Makefile"), ())
        self.assertEqual(owners_of("Makefile @build\n", "sub/Makefile"), ("@build",))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())


class TestWildcards(unittest.TestCase):
    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/trouble.md"), ())

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        content = "/v?.txt @v\n"
        self.assertEqual(owners_of(content, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(content, "v10.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        content = "**/logs @logs\n"
        for path in ("logs/a", "build/logs/a", "deeply/nested/logs/x/y"):
            self.assertEqual(owners_of(content, path), ("@logs",), path)
        self.assertEqual(owners_of(content, "catalogs/a"), ())

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        content = "/src/** @src\n"
        self.assertEqual(owners_of(content, "src/a/b/c.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/src/c.py"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        content = "a/**/b.txt @b\n"
        self.assertEqual(owners_of(content, "a/b.txt"), ("@b",))
        self.assertEqual(owners_of(content, "a/x/y/b.txt"), ("@b",))


class TestOwnerSyntax(unittest.TestCase):
    def test_valid_owners(self) -> None:
        for token in ("@octocat", "@a-b1", "@org/team-name", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owners(self) -> None:
        for token in ("octocat", "@", "@-lead", "@trail-", "@org/", "@org/a/b", "user@host"):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_tokens(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (2, "invalid-owner"))
        self.assertIn("bad, @org/", issue.message)

    def test_invalid_owner_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("* nobody\n", ["a"])
        self.assertEqual(audit.coverage, 0)
        self.assertEqual(audit.unowned, ("a",))


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_rule_winning_for_some_path_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.go @go\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "*.py @py\n/vendor/\n"
        audit = audit_codeowners(content, ["a.py", "README.md", "vendor/c.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))
        self.assertFalse(audit.ok)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "./a.py", "a.py"])
        self.assertEqual(audit.total, 1)

    def test_exact_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n"
        audit = audit_codeowners(content, ["a.py", "b.py", "c.txt"])
        self.assertEqual(
            audit.owner_counts,
            (("@alpha", 2), ("@beta", 2), ("@zeta", 1)),
        )
        again = audit_codeowners(content, ["c.txt", "b.py", "a.py"])
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.coverage, 1)
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual((audit.total, audit.coverage, audit.owner_counts), (0, Fraction(1), ()))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../x"])


if __name__ == "__main__":
    unittest.main()
