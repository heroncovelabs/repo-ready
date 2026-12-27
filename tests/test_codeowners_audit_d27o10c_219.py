import unittest

from repo_ready.codeowners_audit_d27o10c_219 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    owners_for_path,
    parse_codeowners,
    pattern_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return owners_for_path(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([r.line for r in rules], [4])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))

    def test_hash_token_directly_after_pattern_gives_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here @real\n")
        self.assertEqual(rules[0].owners, ())

    def test_inline_comment_text_is_not_reported_as_invalid_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner # not-an-owner !!\n")
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_literal(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_rule_with_no_owners_is_kept(self) -> None:
        rules = parse_codeowners("/vendor/\n")
        self.assertEqual(rules[0].owners, ())


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\n"
        self.assertEqual(owners_of(content, "a.py"), ("@py",))
        self.assertEqual(owners_of(content, "a.md"), ("@everyone",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "*.py @late\n* @early\n"
        self.assertEqual(owners_of(content, "x.py"), ("@early",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@team",))

    def test_invalid_owner_rule_is_skipped_when_resolving(self) -> None:
        content = "* @team\n*.py @bad_owner!\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))

    def test_no_matching_rule_is_unowned(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "src/a.py"), ())


class TestAnchoring(unittest.TestCase):
    def test_bare_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build.log", "a/b/build.log"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build.log", "build.log"))
        self.assertFalse(pattern_matches("/build.log", "a/build.log"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api.md", "docs/api.md"))
        self.assertFalse(pattern_matches("docs/api.md", "x/docs/api.md"))

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("logs/", "a/logs/x.txt"))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/logs/", "logs/x.txt"))
        self.assertFalse(pattern_matches("/logs/", "a/logs/x.txt"))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertFalse(pattern_matches("logs/", "logs"))
        self.assertFalse(pattern_matches("logs/", "a/logs"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(pattern_matches("docs/*", "docs/a/b.md"))
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "d/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))

    def test_double_star_forms(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs"))
        self.assertTrue(pattern_matches("a/**/z.py", "a/z.py"))
        self.assertTrue(pattern_matches("a/**/z.py", "a/b/c/z.py"))
        self.assertTrue(pattern_matches("abc/**", "abc/x/y"))

    def test_directory_pattern_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/src/ @core\n", "src/a/b/c.py"), ("@core",))


class TestAudit(unittest.TestCase):
    def test_owned_and_unowned_partition_files(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "README.md", "b.py", "a.py"])
        self.assertEqual(audit.owned, ("a.py", "b.py"))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(audit.total, 3)

    def test_unowned_files_are_reported(self) -> None:
        audit = audit_codeowners("/docs/ @docs\n", ["docs/a.md", "src/x.py"])
        self.assertEqual(audit.unowned, ("src/x.py",))
        self.assertFalse(audit.ok)

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n"
        audit = audit_codeowners(content, ["z.md", "b.py", "a.py"])
        self.assertEqual(audit.owner_counts, {"@alpha": 2, "@beta": 2, "@zeta": 1})
        self.assertEqual(list(audit.owner_counts), ["@alpha", "@beta", "@zeta"])

    def test_coverage_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_is_100_for_no_files(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.total, 0)

    def test_coverage_rounds_to_two_places(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_invalid_owner_handle_is_reported_and_grants_no_coverage(self) -> None:
        audit = audit_codeowners("*.py @not valid\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.unowned, ("a.py",))
        self.assertEqual(audit.owner_counts, {})

    def test_valid_handles_user_team_email(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_dead_rule_shadowed_by_later_rule_is_reported(self) -> None:
        audit = audit_codeowners("*.py @first\n*.py @second\n", ["a.py"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues], [(1, "shadowed")]
        )

    def test_rule_winning_some_file_is_not_shadowed(self) -> None:
        audit = audit_codeowners("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual([i.kind for i in audit.issues], [])

    def test_rule_matching_no_tracked_file_is_unmatched(self) -> None:
        audit = audit_codeowners("/ghost/ @nobody\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_issues_sorted_by_line(self) -> None:
        audit = audit_codeowners("/ghost/ @a\n*.py @b\n*.py @c\n", ["x.py"])
        self.assertEqual([i.line for i in audit.issues], [1, 2])

    def test_clean_audit_is_ok(self) -> None:
        self.assertTrue(audit_codeowners("* @all\n", ["a"]).ok)


class TestPaths(unittest.TestCase):
    def test_normalize_strips_dot_and_backslashes(self) -> None:
        self.assertEqual(normalize_path("./a\\b.py"), "a/b.py")

    def test_rejects_absolute_and_escaping_paths(self) -> None:
        for bad in ("/etc/passwd", "../x", "C:/x", "a/../../b"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                normalize_path(bad)


if __name__ == "__main__":
    unittest.main()
