import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o6b_109 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
    rule_matches,
)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self):
        rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self):
        rule = parse_codeowners("*.js @js-owner #This is an inline comment.\n")[0]
        self.assertEqual(rule.owners, ("@js-owner",))
        self.assertEqual(rule.invalid_owners, ())

    def test_inline_comment_after_pattern_has_no_owners(self):
        rule = parse_codeowners("*.js #note @js-owner\n")[0]
        self.assertEqual(rule.owners, ())
        self.assertTrue(rule.is_active)

    def test_inline_comment_is_not_reported_as_invalid_owner(self):
        result = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual([i for i in result.issues if i.kind == "invalid-owner"], [])

    def test_escaped_hash_pattern_is_a_pattern_not_a_comment(self):
        rule = parse_codeowners("\\#hash @owner\n")[0]
        self.assertEqual(rule.pattern, "\\#hash")
        self.assertTrue(rule_matches(rule.pattern, "#hash"))

    def test_user_team_and_email_owners_are_valid(self):
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))

    def test_invalid_owner_handles_are_detected(self):
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))
        rule = parse_codeowners("*.md @ok notanowner\n")[0]
        self.assertEqual(rule.invalid_owners, ("notanowner",))
        self.assertFalse(rule.is_active)

    def test_normalize_path_rejects_absolute_and_escaping_paths(self):
        self.assertEqual(normalize_path("a\\b/c.py"), "a/b/c.py")
        for bad in ("/etc/passwd", "../x", "", "."):
            with self.assertRaises(ValueError):
                normalize_path(bad)


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self):
        self.assertTrue(rule_matches("*.log", "a/b/c.log"))
        self.assertTrue(rule_matches("build", "x/build"))
        self.assertTrue(rule_matches("build", "x/build/out.txt"))

    def test_anchored_pattern_matches_only_from_root(self):
        self.assertTrue(rule_matches("/docs/", "docs/a.md"))
        self.assertFalse(rule_matches("/docs/", "x/docs/a.md"))
        self.assertTrue(rule_matches("src/app.py", "src/app.py"))
        self.assertFalse(rule_matches("src/app.py", "x/src/app.py"))

    def test_directory_prefix_owns_everything_beneath(self):
        self.assertTrue(rule_matches("docs/", "docs/guide/intro.md"))
        self.assertTrue(rule_matches("docs", "docs/guide/intro.md"))
        self.assertFalse(rule_matches("docs/", "docsfile.md"))

    def test_star_segment_only_matches_direct_children(self):
        self.assertTrue(rule_matches("docs/*", "docs/a.md"))
        self.assertFalse(rule_matches("docs/*", "docs/build/x.md"))

    def test_double_star_spans_directories(self):
        self.assertTrue(rule_matches("docs/**", "docs/a/b/c.md"))
        self.assertTrue(rule_matches("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(rule_matches("a/**/z.txt", "a/z.txt"))
        self.assertTrue(rule_matches("a/**/z.txt", "a/m/n/z.txt"))

    def test_question_mark_and_character_class(self):
        self.assertTrue(rule_matches("file?.txt", "file1.txt"))
        self.assertFalse(rule_matches("file?.txt", "file12.txt"))
        self.assertTrue(rule_matches("v[0-9].md", "v3.md"))
        self.assertFalse(rule_matches("v[0-9].md", "va.md"))

    def test_wildcards_do_not_cross_slashes(self):
        self.assertFalse(rule_matches("/*.py", "pkg/mod.py"))
        self.assertTrue(rule_matches("/*.py", "mod.py"))


class TestPrecedenceAndResolution(unittest.TestCase):
    def test_last_matching_rule_wins(self):
        rules = parse_codeowners(
            "*       @global\n"
            "/docs/  @docs-team\n"
            "/docs/api.md @api-owner\n"
        )
        self.assertEqual(resolve_owners(rules, "docs/api.md"), ("@api-owner",))
        self.assertEqual(resolve_owners(rules, "docs/intro.md"), ("@docs-team",))
        self.assertEqual(resolve_owners(rules, "src/main.py"), ("@global",))

    def test_later_rule_overrides_earlier_one_even_when_less_specific(self):
        rules = parse_codeowners("/src/special.py @special\n*.py @python\n")
        self.assertEqual(resolve_owners(rules, "src/special.py"), ("@python",))

    def test_rule_with_no_owners_unowns_its_files(self):
        rules = parse_codeowners("* @everyone\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_invalid_rule_is_ignored_during_resolution(self):
        rules = parse_codeowners("* @everyone\n*.py bogus-owner\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@everyone",))

    def test_no_matching_rule_returns_empty(self):
        rules = parse_codeowners("/only/ @x\n")
        self.assertEqual(resolve_owners(rules, "other/file"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @everyone\n"
        "/docs/ @docs-team\n"
        "/docs/api.md @api-owner\n"
        "*.md @markdown\n"
        "/nowhere/ @ghost\n"
        "/vendor/\n"
    )
    FILES = ["src/app.py", "docs/intro.md", "docs/api.md", "README.md", "vendor/lib.c", "bad\\win.txt"]

    def test_unowned_files_are_detected(self):
        result = audit_codeowners("/docs/ @docs\n", ["docs/a.md", "src/b.py"])
        self.assertEqual(result.unowned_files, ("src/b.py",))
        self.assertEqual(result.owned_files, ("docs/a.md",))
        self.assertFalse(result.ok)

    def test_no_unowned_files_when_catch_all_present(self):
        result = audit_codeowners("* @everyone\n", ["a/b.py", "c.txt"])
        self.assertEqual(result.unowned_files, ())
        self.assertTrue(result.ok)

    def test_vendor_rule_without_owners_leaves_files_unowned(self):
        result = audit_codeowners(self.CONTENT, self.FILES)
        self.assertIn("vendor/lib.c", result.unowned_files)

    def test_shadowed_dead_rule_is_reported(self):
        # Line 3 overrides both earlier rules for docs/api.md, so lines 1 and 2 are dead.
        result = audit_codeowners("/docs/api.md @a\n/docs/* @b\n*.md @c\n", ["docs/api.md"])
        shadowed = [i for i in result.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1, 2])

    def test_unmatched_dead_rule_is_reported(self):
        result = audit_codeowners("/nowhere/ @ghost\n*.py @py\n", ["a.py"])
        unmatched = [i for i in result.issues if i.kind == "unmatched"]
        self.assertEqual([(i.line, i.message) for i in unmatched], [(1, "/nowhere/: matches no tracked file")])

    def test_invalid_owner_handles_are_reported_with_line(self):
        result = audit_codeowners("* @ok\n*.py nope @bad-\n", ["a.py"])
        invalid = [i for i in result.issues if i.kind == "invalid-owner"]
        self.assertEqual([i.line for i in invalid], [2])
        self.assertIn("nope", invalid[0].message)

    def test_per_owner_counts_are_deterministic_and_sorted(self):
        result = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(
            dict(result.owner_file_counts),
            {"@everyone": 2, "@markdown": 3},
        )
        self.assertEqual(list(result.owner_file_counts), sorted(result.owner_file_counts))
        again = audit_codeowners(self.CONTENT, reversed(self.FILES))
        self.assertEqual(again.owned_files, result.owned_files)
        self.assertEqual(dict(again.owner_file_counts), dict(result.owner_file_counts))

    def test_multiple_owners_each_count_the_file(self):
        result = audit_codeowners("*.py @a @b\n", ["x.py", "y.py"])
        self.assertEqual(result.owner_file_counts, {"@a": 2, "@b": 2})

    def test_coverage_is_exact_fraction_and_percent(self):
        result = audit_codeowners("/docs/ @docs\n", ["docs/a.md", "src/b.py", "src/c.py", "x/y.md"])
        self.assertEqual(result.total, 4)
        self.assertEqual(result.coverage, Fraction(1, 4))
        self.assertEqual(result.coverage_percent, 25.0)

    def test_coverage_percent_is_rounded_to_two_decimals(self):
        result = audit_codeowners("* @x\n", ["a", "b", "c"])
        self.assertEqual(result.coverage_percent, 100.0)
        result = audit_codeowners("/a @x\n", ["a", "b", "c"])
        self.assertEqual(result.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self):
        result = audit_codeowners("* @x\n", [])
        self.assertEqual(result.coverage, Fraction(1))
        self.assertEqual(result.coverage_percent, 100.0)
        self.assertEqual(result.owner_file_counts, {})

    def test_duplicate_files_are_counted_once(self):
        result = audit_codeowners("* @x\n", ["a.py", "a.py", "./a.py"])
        self.assertEqual(result.owned_files, ("a.py",))


if __name__ == "__main__":
    unittest.main()
