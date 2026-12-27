import random
import unittest

from repo_ready.codeowners_audit_d27o10c_134 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (Rule(4, "*.py", ("@py",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner#note @other\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))

    def test_comment_directly_after_pattern_leaves_rule_without_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))
        self.assertEqual(owners_of("* @d\n*.js #no owner here\n", "a.js"), ())

    def test_escaped_hash_is_a_literal_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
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

    def test_line_with_invalid_owner_is_ignored_for_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())

    def test_multiple_owners_are_returned_in_order(self) -> None:
        content = "* @a @org/b dev@example.com\n"
        self.assertEqual(owners_of(content, "x"), ("@a", "@org/b", "dev@example.com"))


class TestAnchoring(unittest.TestCase):
    def test_pattern_with_leading_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.bin"))
        self.assertFalse(match_pattern("/build", "src/build/out.bin"))

    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.bin"))
        self.assertTrue(match_pattern("build", "src/build/out.bin"))

    def test_pattern_with_middle_slash_is_anchored(self) -> None:
        self.assertTrue(match_pattern("docs/api", "docs/api/v1.md"))
        self.assertFalse(match_pattern("docs/api", "x/docs/api/v1.md"))

    def test_trailing_slash_alone_does_not_anchor(self) -> None:
        self.assertTrue(match_pattern("build/", "src/build/out.bin"))

    def test_anchored_file_pattern_does_not_match_nested_file(self) -> None:
        self.assertTrue(match_pattern("/Makefile", "Makefile"))
        self.assertFalse(match_pattern("/Makefile", "sub/Makefile"))

    def test_unanchored_file_pattern_matches_nested_file(self) -> None:
        self.assertTrue(match_pattern("Makefile", "sub/Makefile"))


class TestDirectoryAndGlobs(unittest.TestCase):
    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "docs/a/b/c.md"), ("@docs",))

    def test_directory_only_pattern_does_not_own_same_named_file(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "docs"), ())

    def test_bare_name_owns_directory_and_files_beneath(self) -> None:
        self.assertEqual(owners_of("docs @docs\n", "docs/a.md"), ("@docs",))

    def test_extension_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.jsx"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/trouble.md"), ())

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("/a*c", "a/bc"))
        self.assertTrue(match_pattern("/a*c", "abbc"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(match_pattern("/v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("/v?.txt", "v10.txt"))
        self.assertFalse(match_pattern("/v?.txt", "v/.txt"))

    def test_leading_double_star_matches_any_depth(self) -> None:
        for path in ("logs/a", "build/logs/a", "deeply/nested/logs/x/y"):
            self.assertTrue(match_pattern("**/logs", path), path)
        self.assertFalse(match_pattern("**/logs", "catalogs/a"))

    def test_trailing_double_star_matches_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/**", "docs"))

    def test_bare_double_star_matches_every_file(self) -> None:
        self.assertTrue(match_pattern("**", "a/b/c"))

    def test_middle_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("a/**/z", "a/z"))
        self.assertTrue(match_pattern("a/**/z", "a/b/c/z"))
        self.assertFalse(match_pattern("a/**/z", "b/a/z/q"))


class TestAuditUnownedAndDeadRules(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        report = audit_codeowners("*.py @py\n", ["a.py", "b.go", "c.md"])
        self.assertEqual(report.unowned, ("b.go", "c.md"))
        self.assertEqual(report.owners_by_path["a.py"], ("@py",))
        self.assertEqual(report.owners_by_path["b.go"], ())

    def test_file_under_clearing_rule_is_unowned(self) -> None:
        report = audit_codeowners("* @d\n/vendor/\n", ["vendor/x.c", "src/y.c"])
        self.assertEqual(report.unowned, ("vendor/x.c",))

    def test_fully_shadowed_rule_is_reported_as_dead(self) -> None:
        content = "/docs/ @early\n* @default\n"
        report = audit_codeowners(content, ["docs/a.md"])
        self.assertEqual(
            [(i.line, i.kind) for i in report.issues], [(1, "shadowed")]
        )
        self.assertIn("overridden by line(s) 2", report.issues[0].message)

    def test_partially_shadowed_rule_is_not_reported(self) -> None:
        content = "*.md @early\n/docs/ @docs\n"
        report = audit_codeowners(content, ["docs/a.md", "README.md"])
        self.assertEqual(report.issues, ())

    def test_rule_matching_no_tracked_file_is_not_reported_as_shadowed(self) -> None:
        report = audit_codeowners("/nothing/ @x\n* @d\n", ["a.py"])
        self.assertEqual(report.issues, ())

    def test_invalid_owner_handle_is_reported_and_rule_is_dead(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        report = audit_codeowners(content, ["README.md"])
        self.assertEqual(
            [(i.line, i.kind) for i in report.issues], [(2, "invalid-owner")]
        )
        self.assertIn("not-an-owner", report.issues[0].message)
        self.assertEqual(report.owners_by_path["README.md"], ("@default",))

    def test_invalid_rule_is_not_reported_as_shadowed(self) -> None:
        content = "*.md @docs bad-owner\n* @d\n"
        report = audit_codeowners(content, ["README.md"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])

    def test_inline_comment_does_not_produce_invalid_owner(self) -> None:
        content = "*.js @js-owner #This is an inline comment.\n"
        report = audit_codeowners(content, ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.owners_by_path["a.js"], ("@js-owner",))

    def test_clean_audit_is_ok(self) -> None:
        self.assertTrue(audit_codeowners("* @d\n", ["a"]).ok)
        self.assertFalse(audit_codeowners("* @d\n", ["a"]).unowned)
        self.assertFalse(audit_codeowners("*.py @p\n", ["a.go"]).ok)


class TestOwnerValidation(unittest.TestCase):
    def test_valid_user_handles(self) -> None:
        for token in ("@octocat", "@a", "@my-team-1", "@" + "a" * 39):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_user_handles(self) -> None:
        for token in ("@", "@-lead", "@trail-", "@double--dash", "@" + "a" * 40, "@a_b", "octocat"):
            self.assertFalse(is_valid_owner(token), token)

    def test_valid_team_handles(self) -> None:
        self.assertTrue(is_valid_owner("@org/docs"))
        self.assertTrue(is_valid_owner("@org/team.name_x-y"))

    def test_invalid_team_handles(self) -> None:
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner("@/team"))
        self.assertFalse(is_valid_owner("@" + "a" * 40 + "/team"))

    def test_valid_email_owner(self) -> None:
        self.assertTrue(is_valid_owner("dev@example.com"))

    def test_invalid_email_owner(self) -> None:
        self.assertFalse(is_valid_owner("dev@localhost"))
        self.assertFalse(is_valid_owner("dev@@example.com"))


class TestCoverageAndCounts(unittest.TestCase):
    def test_coverage_percentage(self) -> None:
        report = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.go", "d.md"])
        self.assertEqual(report.owned_files, 2)
        self.assertEqual(report.total_files, 4)
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_codeowners("*.py @py\n", ["a.py", "b.go", "c.go"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("*.py @py\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())
        self.assertTrue(report.ok)

    def test_per_owner_counts_sorted_by_owner(self) -> None:
        content = "* @zeta\n*.py @alpha @beta\n/docs/ @alpha\n"
        report = audit_codeowners(content, ["a.py", "docs/b.md", "c.txt"])
        self.assertEqual(
            report.owner_counts,
            (("@alpha", 2), ("@beta", 1), ("@zeta", 1)),
        )

    def test_owner_count_ignores_unowned_files(self) -> None:
        report = audit_codeowners("/src/ @s\n", ["src/a", "other/b"])
        self.assertEqual(report.owner_counts, (("@s", 1),))

    def test_duplicate_and_prefixed_paths_are_counted_once(self) -> None:
        report = audit_codeowners("* @d\n", ["./a.py", "/a.py", "a.py"])
        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.owner_counts, (("@d", 1),))

    def test_output_is_deterministic_for_input_order(self) -> None:
        content = "* @d\n*.py @p\n/docs/ @docs\n"
        files = ["docs/a.md", "x.py", "y.go", "z/w.py", "q.md"]
        base = audit_codeowners(content, files)
        rng = random.Random(7)
        for _ in range(5):
            shuffled = files[:]
            rng.shuffle(shuffled)
            other = audit_codeowners(content, shuffled)
            self.assertEqual(other.unowned, base.unowned)
            self.assertEqual(other.owner_counts, base.owner_counts)
            self.assertEqual(other.owners_by_path, base.owners_by_path)
            self.assertEqual(other.coverage_percent, base.coverage_percent)
            self.assertEqual(other.issues, base.issues)


class TestNormalizePath(unittest.TestCase):
    def test_strips_dot_slash_and_leading_slash(self) -> None:
        self.assertEqual(normalize_path("./a/b"), "a/b")
        self.assertEqual(normalize_path("/a/b"), "a/b")
        self.assertEqual(normalize_path("  a  "), "a")


if __name__ == "__main__":
    unittest.main()
