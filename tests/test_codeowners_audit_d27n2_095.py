import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_095 import (
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def kinds(content: str, paths: list[str]) -> list[tuple[int, str]]:
    return [(issue.line, issue.kind) for issue in audit_codeowners(content, paths).issues]


class TestParseComments(unittest.TestCase):
    def test_full_line_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([(rule.line, rule.pattern) for rule in rules], [(4, "*.py")])

    def test_inline_hash_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_hash_yields_no_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #note @@bad\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_pattern_is_a_literal_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @docs\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(match_pattern(rules[0].pattern, "#notes"))

    def test_duplicate_owner_counts_file_once(self) -> None:
        audit = audit_codeowners("* @a @a\n", ["x.py", "y/z.py"])
        self.assertEqual(audit.owner_counts, {"@a": 2})

    def test_duplicate_owner_ignoring_case_is_listed_once(self) -> None:
        rules = parse_codeowners("* @Alice @alice\n")
        self.assertEqual(rules[0].owners, ("@Alice",))

    def test_owner_with_same_handle_in_two_rules_counts_each_file_once(self) -> None:
        audit = audit_codeowners("* @a\n*.py @a @a\n", ["x.py"])
        self.assertEqual(audit.owner_counts, {"@a": 1})


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @global\n*.py @python\n"
        self.assertEqual(owners_of(content, "app/main.py"), ("@python",))
        self.assertEqual(owners_of(content, "README.md"), ("@global",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "*.py @python\n* @global\n"
        self.assertEqual(owners_of(content, "app/main.py"), ("@global",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @global\nvendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.js"), ())
        self.assertEqual(owners_of(content, "src/lib.js"), ("@global",))

    def test_invalid_rule_is_skipped_and_does_not_override(self) -> None:
        content = "* @global\n*.py @not valid\n"
        self.assertEqual(owners_of(content, "a.py"), ("@global",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @python\n", "a.md"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "a/b/c.js"))
        self.assertTrue(match_pattern("docs", "x/docs/readme.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/a.md"))
        self.assertFalse(match_pattern("/docs/", "pkg/docs/a.md"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("apps/web", "apps/web/index.ts"))
        self.assertFalse(match_pattern("apps/web", "x/apps/web/index.ts"))

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build/", "pkg/build/out.o"))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertFalse(match_pattern("build/", "build"))
        self.assertTrue(match_pattern("build", "build"))

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "a/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "a/file12.txt"))
        self.assertFalse(match_pattern("/*.md", "a/b.md"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("apps/**/x.ts", "apps/x.ts"))
        self.assertTrue(match_pattern("apps/**/x.ts", "apps/a/b/x.ts"))
        self.assertTrue(match_pattern("apps/**", "apps/a/b.ts"))
        self.assertFalse(match_pattern("apps/**", "other/a.ts"))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertFalse(match_pattern("doc", "docs/a.md"))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self) -> None:
        content = "*.py @python\n* @global\n"
        self.assertEqual(kinds(content, ["a.py"]), [(1, "shadowed")])

    def test_rule_winning_for_some_path_is_not_shadowed(self) -> None:
        content = "* @global\n*.py @python\n"
        self.assertEqual(kinds(content, ["a.py", "b.md"]), [])

    def test_rule_matching_no_tracked_path_is_unmatched(self) -> None:
        self.assertEqual(kinds("/gone/ @ops\n", ["src/a.py"]), [(1, "unmatched")])

    def test_invalid_owner_rule_is_reported_not_as_dead(self) -> None:
        self.assertEqual(kinds("*.py @bad@owner\n", ["a.py"]), [(1, "invalid-owner")])

    def test_unowned_files_are_listed_and_lower_coverage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md", "d.py"])
        self.assertEqual(audit.unowned, ("b.md", "c.md"))
        self.assertEqual(audit.owned, ("a.py", "d.py"))
        self.assertFalse(audit.ok)

    def test_fully_owned_repository_is_ok(self) -> None:
        self.assertTrue(audit_codeowners("* @all\n", ["a", "b/c"]).ok)

    def test_invalid_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("*.py @bad@owner\n", ["a.py"])
        self.assertEqual(audit.unowned, ("a.py",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ["@user", "@org/team", "dev@example.com", "@a-b", "@org/team.x"]:
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ["user", "@-user", "@user-", "@org/", "@", "a@b", "@" + "a" * 40]:
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_audit_reports_invalid_owner_token_with_line(self) -> None:
        audit = audit_codeowners("# c\n*.py user\n", ["a.py"])
        self.assertEqual(audit.issues[0].line, 2)
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertIn("user", audit.issues[0].message)


class TestCountsAndCoverage(unittest.TestCase):
    CONTENT = "* @global\n*.py @python @Global\ndocs/ @docs\n"
    PATHS = ["a.py", "b/c.py", "docs/x.md", "README.md", "z.txt"]

    def test_per_owner_counts(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.PATHS)
        self.assertEqual(audit.owner_counts, {"@docs": 1, "@global": 4, "@python": 2})

    def test_counts_are_sorted_and_deterministic(self) -> None:
        first = audit_codeowners(self.CONTENT, self.PATHS)
        second = audit_codeowners(self.CONTENT, list(reversed(self.PATHS)))
        self.assertEqual(list(first.owner_counts), ["@docs", "@global", "@python"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owned, second.owned)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("* @a\n", ["./x/y.py", "x\\y.py", "/x/y.py"])
        self.assertEqual(audit.owned, ("x/y.py",))
        self.assertEqual(audit.total, 1)

    def test_coverage_is_exact_fraction_and_percentage(self) -> None:
        audit = audit_codeowners(self.CONTENT + "vendor/\n", self.PATHS + ["vendor/a.js"])
        self.assertEqual(audit.total, 6)
        self.assertEqual(audit.coverage, Fraction(5, 6))
        self.assertEqual(audit.coverage_percent, 83.33)

    def test_coverage_percentage_is_rounded_to_two_places(self) -> None:
        audit = audit_codeowners("* @a\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 100.0)
        audit = audit_codeowners("a @a\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @a\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())
        self.assertEqual([issue.kind for issue in audit.issues], ["unmatched"])


class TestPathNormalization(unittest.TestCase):
    def test_normalize_strips_dot_and_backslashes(self) -> None:
        self.assertEqual(normalize_path("./a\\b/c"), "a/b/c")

    def test_normalize_rejects_parent_segments_and_empty(self) -> None:
        for bad in ["../x", "", "./"]:
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    normalize_path(bad)


if __name__ == "__main__":
    unittest.main()
