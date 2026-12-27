import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_059 import (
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


def issue_kinds(content: str, paths: list[str]) -> list[tuple[int, str]]:
    return [(issue.line, issue.kind) for issue in audit_codeowners(content, paths).issues]


class TestParsing(unittest.TestCase):
    def test_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team\n# another\n"
        )
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"]).issues, ())

    def test_comment_directly_after_owner_without_space_ends_owners(self) -> None:
        self.assertEqual(parse_codeowners("*.js @js-owner#note @other\n")[0].owners, ("@js-owner",))

    def test_hash_token_before_owners_leaves_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("*.js #note @x\n")[0].owners, ())

    def test_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner # not an owner\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_duplicate_owner_on_one_rule_is_collapsed(self) -> None:
        self.assertEqual(parse_codeowners("* @a @a\n")[0].owners, ("@a",))

    def test_duplicate_owner_counts_each_file_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["x.py", "y/z.md"])
        self.assertEqual(audit.owner_counts, (("@a", 2),))

    def test_escaped_hash_pattern_is_a_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@a/b/c"))
        self.assertFalse(is_valid_owner("plain"))
        self.assertFalse(is_valid_owner("@"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_line_is_skipped_for_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())

    def test_resolve_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            owners_of("* @a\n", "../outside.py")
        with self.assertRaises(ValueError):
            owners_of("* @a\n", "/abs/file.py")


class TestAnchoring(unittest.TestCase):
    def test_name_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build"))
        self.assertTrue(pattern_matches("build", "src/build"))
        self.assertTrue(pattern_matches("build", "a/b/build/out.o"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.o"))
        self.assertFalse(pattern_matches("/build", "src/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/index.md"))

    def test_glob_extension_is_unanchored(self) -> None:
        self.assertTrue(pattern_matches("*.js", "a/b/c.js"))
        self.assertFalse(pattern_matches("*.js", "a/b/c.jsx"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(pattern_matches("/docs/*", "docs/start.md"))
        self.assertFalse(pattern_matches("/docs/*", "docs/build/trouble.md"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(pattern_matches("/v?.txt", "v1.txt"))
        self.assertFalse(pattern_matches("/v?.txt", "v10.txt"))

    def test_leading_double_star_matches_any_depth(self) -> None:
        for path in ("logs/a", "build/logs/a", "deep/nested/logs/x/y"):
            self.assertTrue(pattern_matches("**/logs", path), path)
        self.assertFalse(pattern_matches("**/logs", "catalogs/a"))

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        self.assertTrue(pattern_matches("a/**/b", "a/b/x"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b/x"))
        self.assertFalse(pattern_matches("a/**/b", "ab/x"))

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        self.assertTrue(pattern_matches("docs/**", "docs/a/b.md"))
        self.assertFalse(pattern_matches("docs/**", "docs"))

    def test_directory_pattern_owns_contents_at_any_depth_when_unanchored(self) -> None:
        self.assertTrue(pattern_matches("vendor/", "vendor/x/y.c"))
        self.assertTrue(pattern_matches("vendor/", "src/vendor/y.c"))

    def test_anchored_directory_pattern_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/vendor/", "vendor/y.c"))
        self.assertFalse(pattern_matches("/vendor/", "src/vendor/y.c"))

    def test_directory_pattern_does_not_match_plain_file_of_same_name(self) -> None:
        self.assertFalse(pattern_matches("docs/", "docs"))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertFalse(pattern_matches("/src", "srcs/a.py"))
        self.assertTrue(pattern_matches("/src", "src/a.py"))

    def test_normalize_path_accepts_windows_separators(self) -> None:
        self.assertEqual(normalize_path("a\\b\\c.py"), "a/b/c.py")


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_reported_shadowed(self) -> None:
        content = "*.py @early\n* @late\n"
        self.assertEqual(issue_kinds(content, ["a.py", "b.py"]), [(1, "shadowed")])

    def test_rule_winning_some_path_is_not_shadowed(self) -> None:
        content = "* @late\n*.py @early\n"
        self.assertEqual(issue_kinds(content, ["a.py", "README.md"]), [])

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        content = "/docs/ @one\n/docs/ @two\n"
        self.assertEqual(issue_kinds(content, ["docs/a.md"]), [(1, "shadowed")])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        self.assertEqual(issue_kinds("*.rs @rust\n", ["a.py"]), [])

    def test_shadowed_issue_names_overriding_lines(self) -> None:
        issues = audit_codeowners("*.py @early\n* @late\n", ["a.py"]).issues
        self.assertEqual(len(issues), 1)
        self.assertIn("line(s) 2", issues[0].message)


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_owner_handles_are_reported_with_line(self) -> None:
        content = "* @ok\n*.md @-bad plain @a/b/c\n"
        issues = audit_codeowners(content, ["README.md"]).issues
        self.assertEqual([(i.line, i.kind) for i in issues], [(2, "invalid-owner")])
        self.assertIn("@-bad", issues[0].message)
        self.assertIn("plain", issues[0].message)

    def test_invalid_owner_rule_does_not_grant_ownership(self) -> None:
        audit = audit_codeowners("*.md @docs bad\n", ["README.md"])
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_invalid_rule_does_not_shadow_earlier_valid_rule(self) -> None:
        content = "* @default\n*.md bad-owner\n"
        audit = audit_codeowners(content, ["README.md"])
        self.assertEqual(audit.owned, ("README.md",))
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnownedFiles(unittest.TestCase):
    def test_unmatched_files_are_listed_as_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.go", "c/d.txt"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.go", "c/d.txt"))
        self.assertFalse(audit.ok)

    def test_file_under_ownership_clearing_rule_is_unowned(self) -> None:
        audit = audit_codeowners("* @all\n/vendor/\n", ["vendor/x.c", "src/a.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("src/a.c",))

    def test_assignments_cover_every_path_with_effective_owners(self) -> None:
        audit = audit_codeowners("* @all\n*.py @py\n", ["b.py", "a.md"])
        self.assertEqual(
            audit.assignments,
            (("a.md", ("@all",)), ("b.py", ("@py",))),
        )

    def test_fully_owned_clean_audit_is_ok(self) -> None:
        self.assertTrue(audit_codeowners("* @all\n", ["a", "b/c"]).ok)


class TestCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_count_each_file_once(self) -> None:
        content = "* @team-b @team-a\n*.py @team-c\n"
        audit = audit_codeowners(content, ["x.py", "y.md", "z/w.md"])
        self.assertEqual(
            audit.owner_counts,
            (("@team-a", 2), ("@team-b", 2), ("@team-c", 1)),
        )

    def test_files_with_no_owner_are_not_counted_for_anyone(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.go"])
        self.assertEqual(audit.owner_counts, (("@py", 1),))

    def test_coverage_percentage_is_rounded_and_exact_for_thirds(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.go", "c.go"])
        self.assertEqual(audit.coverage, 33.33)
        self.assertEqual(audit.total, 3)

    def test_full_coverage_is_one_hundred(self) -> None:
        self.assertEqual(audit_codeowners("* @all\n", ["a", "b"]).coverage, 100.0)

    def test_empty_tracked_set_is_full_coverage(self) -> None:
        self.assertEqual(audit_codeowners("* @all\n", []).coverage, 100.0)

    def test_invalid_owner_rule_grants_no_coverage(self) -> None:
        self.assertEqual(audit_codeowners("* bad\n", ["a.py"]).coverage, 0.0)

    def test_audit_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b @a\n"
        first = audit_codeowners(content, ["z.py", "a.md", "m/q.py", "a.md"])
        second = audit_codeowners(content, ["m/q.py", "a.md", "z.py"])
        self.assertEqual(first, second)
        self.assertEqual(first.owned, ("a.md", "m/q.py", "z.py"))
        self.assertEqual(first.unowned, ())
        self.assertEqual(first.coverage, 100.0)
        self.assertIsInstance(first.coverage, float)
        self.assertEqual(Fraction(len(first.owned), first.total), Fraction(1))


if __name__ == "__main__":
    unittest.main()
