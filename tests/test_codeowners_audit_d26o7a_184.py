import unittest

from repo_ready.codeowners_audit_d26o7a_184 import (
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
)


class ParseTests(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_pattern_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_literal(self) -> None:
        rules = parse_codeowners("\\#literal @owner\n")
        self.assertEqual(rules[0].pattern, "\\#literal")
        self.assertTrue(match_pattern(rules[0].pattern, "#literal"))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @general\n*.py @python\n")
        self.assertEqual(effective_owners(rules, "app/x.py"), ("@python",))
        self.assertEqual(effective_owners(rules, "README.md"), ("@general",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        rules = parse_codeowners("/src/ @first\n/src/ @second\n")
        self.assertEqual(effective_owners(rules, "src/a.py"), ("@second",))

    def test_rule_without_owners_clears_earlier_ownership(self) -> None:
        rules = parse_codeowners("* @team\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(effective_owners(rules, "src/main.c"), ("@team",))

    def test_invalid_rule_is_skipped_during_resolution(self) -> None:
        rules = parse_codeowners("* @team\n*.py notanowner\n")
        self.assertEqual(effective_owners(rules, "a.py"), ("@team",))


class AnchoringTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("*.md", "intro.md"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build.sh", "build.sh"))
        self.assertFalse(match_pattern("/build.sh", "tools/build.sh"))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        self.assertTrue(match_pattern("docs/*.md", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*.md", "site/docs/a.md"))

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("logs/", "app/logs/today.txt"))
        self.assertTrue(match_pattern("logs/", "logs/today.txt"))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/logs/", "logs/today.txt"))
        self.assertFalse(match_pattern("/logs/", "app/logs/today.txt"))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertFalse(match_pattern("logs/", "logs"))
        self.assertTrue(match_pattern("logs", "logs"))

    def test_directory_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertFalse(match_pattern("/doc/", "docs/a.md"))
        self.assertFalse(match_pattern("/doc", "docs/a.md"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/deep/a.md"))

    def test_double_star_forms(self) -> None:
        self.assertTrue(match_pattern("**/test", "a/b/test/x.py"))
        self.assertTrue(match_pattern("a/**/b", "a/b/c.py"))
        self.assertTrue(match_pattern("a/**/b", "a/x/y/b/c.py"))
        self.assertTrue(match_pattern("apps/**", "apps/web/index.ts"))
        self.assertFalse(match_pattern("apps/**", "apps"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "x/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file12.txt"))

    def test_paths_are_normalized_and_must_stay_inside_repo(self) -> None:
        self.assertEqual(normalize_path("./src//a.py"), "src/a.py")
        with self.assertRaises(ValueError):
            normalize_path("../outside.py")
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")


class AuditTests(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        audit = audit_codeowners("/src/ @dev\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_rule_without_owners_leaves_files_unowned(self) -> None:
        audit = audit_codeowners("* @dev\n/vendor/\n", ["vendor/x.c", "a.py"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))

    def test_invalid_owner_is_reported_and_grants_no_coverage(self) -> None:
        audit = audit_codeowners("*.py notanowner\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.unowned, ("a.py",))

    def test_invalid_owner_token_is_named_in_issue(self) -> None:
        audit = audit_codeowners("*.py @ok bad-owner\n", ["a.py"])
        self.assertIn("bad-owner", audit.issues[0].message)
        self.assertEqual(audit.unowned, ("a.py",))

    def test_comment_text_after_owner_is_not_reported_as_invalid(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_shadowed_rule_is_reported(self) -> None:
        audit = audit_codeowners("*.py @old\n*.py @new\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_winning_for_some_path_is_not_shadowed(self) -> None:
        audit = audit_codeowners("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(audit.issues, ())

    def test_dead_rule_matching_no_tracked_path_is_reported(self) -> None:
        audit = audit_codeowners("/gone/ @dev\n", ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "dead")])

    def test_dead_and_shadowed_rules_are_distinguished(self) -> None:
        audit = audit_codeowners("*.go @go\n*.py @old\n*.py @new\n", ["a.py"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues],
            [(1, "dead"), (2, "shadowed")],
        )

    def test_per_owner_counts_are_sorted_and_count_each_owner(self) -> None:
        audit = audit_codeowners(
            "* @zed @amy\n*.py @bob\n",
            ["a.py", "b.py", "c.txt"],
        )
        self.assertEqual(audit.owner_counts, (("@amy", 1), ("@bob", 2), ("@zed", 1)))

    def test_coverage_percent_is_exact_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @dev\n", ["a.py", "b.py", "c.txt"])
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_100_percent_and_ok(self) -> None:
        audit = audit_codeowners("* @dev\n", ["a.py", "b/c.py"])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        audit = audit_codeowners("* @dev\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())

    def test_duplicate_tracked_paths_are_counted_once_and_sorted(self) -> None:
        audit = audit_codeowners("* @dev\n", ["b.py", "a.py", "./a.py"])
        self.assertEqual(audit.owned, ("a.py", "b.py"))
        self.assertEqual(audit.owner_counts, (("@dev", 2),))


if __name__ == "__main__":
    unittest.main()
