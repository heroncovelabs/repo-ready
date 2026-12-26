import unittest

from repo_ready.codeowners_audit_d26o7b_109 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    matches_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_after_rule_is_neither_valid_nor_invalid_owner(self) -> None:
        rules = parse_codeowners("*.css #@not a valid owner!\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.css", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_pattern_leaves_rule_without_owners(self) -> None:
        self.assertEqual(owners_of("docs/ # nobody\n", "docs/a.md"), ())

    def test_escaped_hash_is_a_literal_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPatternSyntax(unittest.TestCase):
    def test_trailing_slash_matches_everything_beneath_directory(self) -> None:
        self.assertTrue(matches_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(matches_pattern("docs/", "docs/a.md"))

    def test_trailing_slash_does_not_match_plain_file_of_same_name(self) -> None:
        self.assertFalse(matches_pattern("docs/", "docs"))

    def test_directory_prefix_without_slash_also_owns_contents(self) -> None:
        self.assertTrue(matches_pattern("docs", "docs/a/b.md"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(matches_pattern("*.js", "src/app/index.js"))
        self.assertFalse(matches_pattern("src/*.js", "src/app/index.js"))
        self.assertTrue(matches_pattern("src/*.js", "src/index.js"))

    def test_final_star_segment_only_matches_direct_children(self) -> None:
        self.assertTrue(matches_pattern("docs/*", "docs/guide.md"))
        self.assertFalse(matches_pattern("docs/*", "docs/build/troubleshoot.md"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(matches_pattern("file?.txt", "file1.txt"))
        self.assertFalse(matches_pattern("file?.txt", "file10.txt"))
        self.assertFalse(matches_pattern("a?b", "a/b"))

    def test_double_star_spans_any_number_of_directories(self) -> None:
        self.assertTrue(matches_pattern("**/logs", "logs"))
        self.assertTrue(matches_pattern("**/logs", "x/y/logs/a.txt"))
        self.assertTrue(matches_pattern("apps/**/main.py", "apps/main.py"))
        self.assertTrue(matches_pattern("apps/**/main.py", "apps/a/b/main.py"))
        self.assertTrue(matches_pattern("apps/**", "apps/a/b.txt"))
        self.assertFalse(matches_pattern("apps/**", "apps"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_later_rule_overrides_earlier_even_when_less_specific(self) -> None:
        content = "/src/app.py @specific\n* @catch-all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@catch-all",))

    def test_rule_order_not_specificity_decides(self) -> None:
        content = "*.md @docs\ndocs/ @writers\n"
        self.assertEqual(owners_of(content, "docs/x.md"), ("@writers",))
        reordered = "docs/ @writers\n*.md @docs\n"
        self.assertEqual(owners_of(reordered, "docs/x.md"), ("@docs",))

    def test_rule_without_owners_unowns_matching_paths(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build.log @ops\n", "build.log"), ("@ops",))
        self.assertEqual(owners_of("build.log @ops\n", "a/b/build.log"), ("@ops",))

    def test_leading_slash_anchors_to_repository_root(self) -> None:
        self.assertEqual(owners_of("/build.log @ops\n", "build.log"), ("@ops",))
        self.assertEqual(owners_of("/build.log @ops\n", "a/build.log"), ())

    def test_inner_slash_anchors_to_repository_root(self) -> None:
        self.assertEqual(owners_of("apps/web @fe\n", "apps/web/index.ts"), ("@fe",))
        self.assertEqual(owners_of("apps/web @fe\n", "x/apps/web/index.ts"), ())

    def test_trailing_slash_only_does_not_anchor(self) -> None:
        self.assertEqual(owners_of("build/ @ops\n", "x/build/a.o"), ("@ops",))


class TestDeadRulesAndInvalidOwners(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_dead(self) -> None:
        audit = audit_codeowners("*.py @a\n*.py @b\n", ["x.py", "pkg/y.py"])
        dead = [i for i in audit.issues if i.kind == "dead-rule"]
        self.assertEqual([i.line for i in dead], [1])
        self.assertIn("2", dead[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("*.py @a\n/x.py @b\n", ["x.py", "y.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "dead-rule"], [])

    def test_rule_matching_no_files_is_not_reported_as_dead(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["x.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_handle_is_reported_and_rule_ignored(self) -> None:
        content = "* @team\n*.py @bad_handle!\n"
        audit = audit_codeowners(content, ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertEqual(audit.owners_by_path["a.py"], ("@team",))

    def test_comment_text_is_never_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())

    def test_owner_token_validity(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@a/"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestAuditUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed_sorted(self) -> None:
        audit = audit_codeowners("/src/ @dev\n", ["src/b.py", "README.md", "src/a.py"])
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_duplicate_and_unnormalized_paths_are_counted_once(self) -> None:
        audit = audit_codeowners("* @dev\n", ["a.py", "./a.py", "a.py"])
        self.assertEqual(audit.total_files, 1)

    def test_path_escaping_repository_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../outside.py")
        with self.assertRaises(ValueError):
            normalize_path("/abs/path.py")

    def test_per_owner_counts_are_sorted_and_case_folded(self) -> None:
        content = "* @Zed\n*.py @alpha @Zed\n"
        audit = audit_codeowners(content, ["a.py", "b.txt", "c.py"])
        self.assertEqual(list(audit.owner_counts), ["@alpha", "@zed"])
        self.assertEqual(audit.owner_counts, {"@alpha": 2, "@zed": 3})

    def test_counts_are_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_codeowners(content, ["x.py", "y.md", "z.py"])
        second = audit_codeowners(content, ["z.py", "y.md", "x.py"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owners_by_path, second.owners_by_path)

    def test_coverage_percent_counts_owned_share(self) -> None:
        audit = audit_codeowners("*.py @dev\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.owned_files, 2)
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_is_rounded_and_full_when_empty(self) -> None:
        audit = audit_codeowners("*.py @dev\n", ["a.py", "b.py", "c.py"])
        self.assertEqual(audit.coverage_percent, 100.0)
        partial = audit_codeowners("*.py @dev\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(partial.coverage_percent, 33.33)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)
        self.assertTrue(audit_codeowners("* @dev\n", ["a"]).ok)


if __name__ == "__main__":
    unittest.main()
