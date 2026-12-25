import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o6a_021 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_skips_blank_and_comment_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py\n   # indented comment\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(3, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_tokens_are_not_reported_as_invalid(self) -> None:
        audit = audit_codeowners("*.js @js-owner # not an owner, nor bad-owner\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owner_counts, (("@js-owner", 1),))

    def test_rule_with_only_inline_comment_has_no_owners(self) -> None:
        rules = parse_codeowners("/vendor/ # cleared on purpose\n")
        self.assertEqual(rules[0].owners, ())

    def test_escaped_hash_is_a_literal_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_comment_inside_owner_list_is_not_an_owner(self) -> None:
        rules = parse_codeowners("* @a #@b\n")
        self.assertEqual(rules[0].owners, ("@a",))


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

    def test_rule_with_invalid_owner_is_skipped_in_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())

    def test_resolve_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            resolve_owners(parse_codeowners("* @a\n"), "../etc/passwd")
        with self.assertRaises(ValueError):
            resolve_owners(parse_codeowners("* @a\n"), "/abs/path")


class TestAnchoring(unittest.TestCase):
    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        content = "apps/ @apps\n"
        self.assertEqual(owners_of(content, "apps/x.py"), ("@apps",))
        self.assertEqual(owners_of(content, "nested/apps/x/y.py"), ("@apps",))

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("Makefile @build\n", "a/b/Makefile"), ("@build",))

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_file_pattern_owns_directory_beneath_it(self) -> None:
        self.assertEqual(owners_of("/lib @l\n", "lib/x/y.py"), ("@l",))


class TestGlobs(unittest.TestCase):
    def test_star_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("/*.js @js\n", "a/c.js"), ())

    def test_final_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/trouble.md"), ())

    def test_question_mark_matches_one_character(self) -> None:
        content = "/v?.txt @v\n"
        self.assertEqual(owners_of(content, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(content, "v10.txt"), ())

    def test_character_class(self) -> None:
        self.assertEqual(owners_of("/log[12].txt @l\n", "log2.txt"), ("@l",))
        self.assertEqual(owners_of("/log[12].txt @l\n", "log3.txt"), ())
        self.assertEqual(owners_of("/log[!12].txt @l\n", "log3.txt"), ("@l",))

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


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_rule_winning_for_some_path_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_file_is_unmatched(self) -> None:
        audit = audit_codeowners("/gone/ @g\n*.py @py\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_shadowed_rule_without_owners_is_still_dead(self) -> None:
        audit = audit_codeowners("*.md @docs\n*.md\n", ["README.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_invalid_rule_is_reported_as_invalid_not_dead(self) -> None:
        audit = audit_codeowners("* @ok\n*.md nobody\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])


class TestOwnerValidation(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        for token in ("@octocat", "@a-b1", "@org/team-name", "@org/team_x.y", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owner_forms(self) -> None:
        for token in (
            "octocat", "@", "@-lead", "@trail-", "@dou--ble", "@org/", "@org/team/extra",
            "@" + "a" * 40, "@" + "a" * 40 + "/team", "user@", "user@host", "@user@example.com",
        ):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_each_invalid_owner_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (2, "invalid-owner"))
        self.assertIn("bad, @org/", issue.message)


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["a.py", "README.md", "vendor/c.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))
        self.assertFalse(audit.ok)

    def test_invalid_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("* nobody\n", ["a"])
        self.assertEqual(audit.unowned, ("a",))
        self.assertEqual(audit.coverage, 0)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "./a.py", "a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(normalize_path("./x//y\\z.txt"), "x/y/z.txt")

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../x"])

    def test_exact_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual((audit.coverage, audit.coverage_percent), (1, 100.0))
        self.assertTrue(audit.ok)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual((audit.total, audit.coverage, audit.coverage_percent), (0, 1, 100.0))


class TestOwnerCounts(unittest.TestCase):
    def test_counts_are_per_owner_and_sorted(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n/docs/ @alpha\n"
        audit = audit_codeowners(content, ["a.py", "b.py", "docs/x.md", "c.txt", "d.txt"])
        self.assertEqual(
            audit.owner_counts, (("@alpha", 3), ("@beta", 2), ("@zeta", 2))
        )

    def test_counts_are_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_codeowners(content, ["z.py", "a.md", "m.py"])
        second = audit_codeowners(content, ["m.py", "a.md", "z.py"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owner_counts, (("@a", 1), ("@b", 2)))

    def test_unowned_files_are_not_counted(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["vendor/a.py", "b.md"])
        self.assertEqual(audit.owner_counts, ())

    def test_duplicate_owner_on_one_rule_counts_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["f"])
        self.assertEqual(audit.owner_counts, (("@a", 1),))


if __name__ == "__main__":
    unittest.main()
