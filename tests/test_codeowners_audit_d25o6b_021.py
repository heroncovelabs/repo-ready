import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o6b_021 import (
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_blank_and_whole_line_comments(self):
        rules = parse_codeowners("# header\n\n   \n*.md @docs\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.md")])

    def test_inline_comment_is_not_an_owner(self):
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_pattern_yields_no_owners(self):
        rules = parse_codeowners("*.js #This is an inline comment @nobody\n")
        self.assertEqual(rules[0].owners, ())

    def test_comment_glued_to_owner_ends_owner_list(self):
        rules = parse_codeowners("*.js @js-owner#note @other\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))

    def test_escaped_hash_is_a_pattern(self):
        rules = parse_codeowners("\\#literal @owner\n")
        self.assertEqual(rules[0].pattern, "\\#literal")
        self.assertTrue(match_pattern("\\#literal", "#literal"))

    def test_invalid_owner_reported_but_kept(self):
        rules = parse_codeowners("*.py @good not-an-owner\n")
        self.assertEqual(rules[0].owners, ("@good", "not-an-owner"))
        self.assertEqual(rules[0].invalid_owners, ("not-an-owner",))

    def test_owner_handle_validation(self):
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@my-org/core-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@bad-"))
        self.assertFalse(is_valid_owner("@a--b"))
        self.assertFalse(is_valid_owner("@"))
        self.assertFalse(is_valid_owner("plainword"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class PatternTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self):
        self.assertTrue(match_pattern("docs", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs", "x/docs/a.md"))
        self.assertTrue(match_pattern("*.js", "src/deep/app.js"))

    def test_anchored_pattern_only_matches_from_root(self):
        self.assertTrue(match_pattern("/docs", "docs/a.md"))
        self.assertFalse(match_pattern("/docs", "x/docs/a.md"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_trailing_slash_matches_directories_only(self):
        self.assertTrue(match_pattern("build/", "build/out/x.bin"))
        self.assertFalse(match_pattern("build/", "build"))
        self.assertFalse(match_pattern("build/", "src/build"))
        self.assertTrue(match_pattern("/build/", "build/x"))
        self.assertFalse(match_pattern("/build/", "a/build/x"))

    def test_glob_wildcards_do_not_cross_slash(self):
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/sub/a.py"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "dir/file12.txt"))

    def test_star_last_segment_matches_direct_children_only(self):
        self.assertTrue(match_pattern("docs/*", "docs/getting-started.md"))
        self.assertFalse(match_pattern("docs/*", "docs/build-app/troubleshooting.md"))

    def test_double_star_forms(self):
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("**/logs", "logs/x.txt"))
        self.assertTrue(match_pattern("apps/**", "apps/web/index.ts"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/z.txt"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/b/c/z.txt"))
        self.assertFalse(match_pattern("a/**/z.txt", "b/a/z.txt"))


class PrecedenceTests(unittest.TestCase):
    RULES = parse_codeowners(
        "* @everyone\n"
        "*.js @js\n"
        "/src/ @src\n"
        "/src/legacy/ @legacy\n"
    )

    def test_last_matching_rule_wins(self):
        self.assertEqual(resolve_owners(self.RULES, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(self.RULES, "web/app.js"), ("@js",))
        self.assertEqual(resolve_owners(self.RULES, "src/main.py"), ("@src",))
        self.assertEqual(resolve_owners(self.RULES, "src/legacy/old.js"), ("@legacy",))

    def test_later_rule_overrides_earlier_even_if_less_specific(self):
        rules = parse_codeowners("/src/ @src\n*.py @pyteam\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@pyteam",))

    def test_rule_without_owners_clears_ownership(self):
        rules = parse_codeowners("* @team\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(rules, "app.c"), ("@team",))

    def test_invalid_rule_is_ignored_when_resolving(self):
        rules = parse_codeowners("*.py @good\n*.py bad-owner\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@good",))

    def test_normalizes_leading_dot_slash(self):
        self.assertEqual(resolve_owners(self.RULES, "./src/main.py"), ("@src",))


class AuditTests(unittest.TestCase):
    def test_unowned_files_detected(self):
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertFalse(audit.ok)

    def test_shadowed_dead_rule_reported(self):
        content = "/docs/ @docs\n*.md @writers\n"
        audit = audit_codeowners(content, ["docs/guide.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_unmatched_dead_rule_reported(self):
        audit = audit_codeowners("/gone/ @ghost\n", ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_rule_that_wins_somewhere_is_not_dead(self):
        audit = audit_codeowners("* @a\n*.md @b\n", ["x.md", "y.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_issue_reported(self):
        audit = audit_codeowners("*.py @ok not$valid\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.unowned, ("a.py",))

    def test_inline_comment_does_not_create_invalid_owner_issue(self):
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owner_counts, {"@js-owner": 1})

    def test_per_owner_counts_are_deterministic_and_sorted(self):
        content = "* @zed\n/web/ @amy @zed\n"
        files = ["web/b.ts", "web/a.ts", "api/x.py", "README.md"]
        audit = audit_codeowners(content, files)
        self.assertEqual(audit.owner_counts, {"@amy": 2, "@zed": 4})
        self.assertEqual(list(audit.owner_counts), ["@amy", "@zed"])
        again = audit_codeowners(content, reversed(files))
        self.assertEqual(again.owner_counts, audit.owner_counts)
        self.assertEqual(again.owned, audit.owned)

    def test_coverage_fraction_and_percent(self):
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "src/b.py", "x.md", "y.md"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit.total, 4)

    def test_duplicate_paths_counted_once(self):
        audit = audit_codeowners("* @a\n", ["x.py", "./x.py", "/x.py"])
        self.assertEqual(audit.total, 1)

    def test_empty_file_list_is_fully_covered(self):
        audit = audit_codeowners("* @a\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.unowned, ())
        self.assertEqual([i.kind for i in audit.issues], ["unmatched"])

    def test_ok_when_clean(self):
        audit = audit_codeowners("* @a\n", ["x.py"])
        self.assertTrue(audit.ok)


if __name__ == "__main__":
    unittest.main()
