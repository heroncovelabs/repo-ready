import unittest

from repo_ready.codeowners_audit_d25o6a_084 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_blank_lines_and_full_line_comments(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_words_are_not_reported_as_invalid(self) -> None:
        audit = audit_codeowners("*.js @js-owner #not valid! ### owner\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_comment_directly_after_pattern_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #@js-owner\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_is_a_literal_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @docs\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(pattern_matches(rules[0].pattern, "#notes"))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/core-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@bad--name"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))
        self.assertFalse(is_valid_owner("@org/"))

    def test_invalid_owner_recorded_on_rule(self) -> None:
        rules = parse_codeowners("*.md @ok bad-owner @team/x\n")
        self.assertEqual(rules[0].invalid_owners, ("bad-owner",))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @general\n*.py @py\nsrc/*.py @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "lib/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@general",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        rules = parse_codeowners("/docs/ @first\n/docs/guide.md @second\n")
        self.assertEqual(resolve_owners(rules, "docs/guide.md"), ("@second",))
        self.assertEqual(resolve_owners(rules, "docs/other.md"), ("@first",))

    def test_rule_without_owners_clears_earlier_ownership(self) -> None:
        rules = parse_codeowners("* @team\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(rules, "src/main.c"), ("@team",))

    def test_invalid_rule_is_skipped_so_earlier_rule_applies(self) -> None:
        rules = parse_codeowners("*.py @py\n*.py not-an-owner\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@py",))

    def test_no_matching_rule_gives_no_owners(self) -> None:
        rules = parse_codeowners("*.py @py\n")
        self.assertEqual(resolve_owners(rules, "notes.txt"), ())

    def test_resolve_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            resolve_owners(parse_codeowners("* @a\n"), "../etc/passwd")
        with self.assertRaises(ValueError):
            normalize_path("/abs/path")


class AnchoringTests(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.log", "a.log"))
        self.assertTrue(pattern_matches("*.log", "deep/nested/a.log"))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/*.md", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*.md", "x/docs/a.md"))

    def test_leading_slash_anchors_single_segment(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.o"))
        self.assertFalse(pattern_matches("/build", "src/build/out.o"))

    def test_unanchored_directory_matches_anywhere(self) -> None:
        self.assertTrue(pattern_matches("build/", "src/build/out.o"))
        self.assertTrue(pattern_matches("build/", "build/out.o"))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertFalse(pattern_matches("build/", "build"))
        self.assertFalse(pattern_matches("/build/", "src/build/x"))

    def test_single_star_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(pattern_matches("a*c", "a/b/c"))
        self.assertTrue(pattern_matches("a?c", "abc"))
        self.assertFalse(pattern_matches("a?c", "a/c"))

    def test_double_star_forms(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "x/y/logs/a.txt"))
        self.assertTrue(pattern_matches("apps/**", "apps/web/index.ts"))
        self.assertTrue(pattern_matches("a/**/z", "a/z"))
        self.assertTrue(pattern_matches("a/**/z", "a/b/c/z"))

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertFalse(pattern_matches("doc", "docs/a.md"))
        self.assertFalse(pattern_matches("/src", "srcs/a.py"))


class DeadRuleTests(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self) -> None:
        content = "*.py @first\n*.py @second\n"
        audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues],
            [(1, "shadowed")],
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "* @all\n/docs/ @docs\n/docs/a.md @a\n"
        audit = audit_codeowners(content, ["docs/a.md", "docs/b.md", "x.txt"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_unmatched(self) -> None:
        audit = audit_codeowners("*.rs @rust\n*.py @py\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_shadowed_by_cleared_ownership_rule(self) -> None:
        audit = audit_codeowners("*.py @py\n*.py\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertEqual(audit.unowned, ("a.py",))

    def test_invalid_owner_reported_with_line(self) -> None:
        audit = audit_codeowners("# c\n*.py notvalid\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertFalse(audit.ok)

    def test_invalid_rule_is_not_also_reported_as_dead(self) -> None:
        audit = audit_codeowners("*.py @py\n*.py notvalid\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])


class CoverageTests(unittest.TestCase):
    def test_unowned_files_are_detected(self) -> None:
        content = "*.py @py\n"
        audit = audit_codeowners(content, ["b.txt", "a.py", "c.md"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.txt", "c.md"))
        self.assertFalse(audit.ok)

    def test_file_with_no_matching_rule_is_unowned(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["README.md"])
        self.assertEqual(audit.unowned, ("README.md",))

    def test_duplicate_and_unnormalized_paths_are_counted_once(self) -> None:
        audit = audit_codeowners("* @all\n", ["a/b.txt", "./a/b.txt", "a\\b.txt"])
        self.assertEqual(audit.owned, ("a/b.txt",))
        self.assertEqual(audit.total, 1)

    def test_per_owner_file_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @zed\ndocs/ @amy\n"
        paths = ["x.py", "docs/a.md", "README.md", "src/y.py"]
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(first.owner_file_counts, (("@amy", 3), ("@zed", 3)))
        self.assertEqual(first, second)

    def test_owner_count_for_each_owner_of_one_file(self) -> None:
        audit = audit_codeowners("*.py @a @b\n", ["x.py"])
        self.assertEqual(audit.owner_file_counts, (("@a", 1), ("@b", 1)))

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.txt"])
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_one_hundred_and_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a.py", "b/c.txt"])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_empty_tracked_list_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, ())

    def test_clearing_rule_does_not_count_toward_coverage(self) -> None:
        audit = audit_codeowners("* @all\nvendor/\n", ["vendor/x.c", "src/y.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.coverage_percent, 50.0)


if __name__ == "__main__":
    unittest.main()
