import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o9a_109 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owner,
)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blanks_are_skipped(self):
        rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self):
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_words_are_not_reported_as_invalid_owners(self):
        audit = audit_codeowners("*.js @js-owner #not an owner, really\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertTrue(audit.ok)

    def test_comment_only_after_pattern_leaves_no_owners(self):
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_a_pattern_not_a_comment(self):
        rules = parse_codeowners("\\#notes @docs\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertEqual(rules[0].owners, ("@docs",))
        self.assertTrue(pattern_matches("\\#notes", "#notes"))

    def test_owner_validation(self):
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@bad--name"))


class TestPrecedence(unittest.TestCase):
    CONTENT = "* @everyone\n*.py @py\ndocs/ @docs\nsrc/core.py @core\n"

    def test_last_matching_rule_wins(self):
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(resolve_owner(rules, "src/core.py"), ("@core",))
        self.assertEqual(resolve_owner(rules, "tools/x.py"), ("@py",))
        self.assertEqual(resolve_owner(rules, "docs/a/b.md"), ("@docs",))
        self.assertEqual(resolve_owner(rules, "README.md"), ("@everyone",))

    def test_later_rule_overrides_earlier_even_if_less_specific(self):
        rules = parse_codeowners("/src/ @early\n/src/x.txt @late\n/src/ @final\n")
        self.assertEqual(resolve_owner(rules, "src/x.txt"), ("@final",))

    def test_rule_without_owners_unowns_the_path(self):
        rules = parse_codeowners("* @all\nvendor/\n")
        self.assertEqual(resolve_owner(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owner(rules, "app.c"), ("@all",))

    def test_invalid_owner_rule_is_ignored_for_resolution(self):
        rules = parse_codeowners("* @safe\n*.py notanowner\n")
        self.assertEqual(resolve_owner(rules, "a.py"), ("@safe",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self):
        self.assertTrue(pattern_matches("*.log", "a.log"))
        self.assertTrue(pattern_matches("*.log", "x/y/a.log"))
        self.assertFalse(pattern_matches("*.log", "a.logx"))

    def test_leading_slash_anchors_to_root(self):
        self.assertTrue(pattern_matches("/build", "build"))
        self.assertFalse(pattern_matches("/build", "src/build"))

    def test_middle_slash_anchors_to_root(self):
        self.assertTrue(pattern_matches("docs/guide.md", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/guide.md", "x/docs/guide.md"))

    def test_unanchored_name_matches_directory_and_contents(self):
        self.assertTrue(pattern_matches("build", "build/out/a.o"))
        self.assertTrue(pattern_matches("build", "pkg/build/a.o"))

    def test_trailing_slash_matches_directory_contents_only(self):
        self.assertTrue(pattern_matches("logs/", "logs/a/b.txt"))
        self.assertTrue(pattern_matches("logs/", "x/logs/b.txt"))
        self.assertFalse(pattern_matches("logs/", "logs"))

    def test_wildcard_does_not_cross_directories(self):
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("**/test", "a/b/test/x.py"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b/z"))

    def test_question_mark_matches_one_character(self):
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_shadowed_rule_is_dead(self):
        content = "*.py @first\n*.py @second\n"
        audit = audit_codeowners(content, ["a.py", "b.py"])
        dead = [(i.line, i.message) for i in audit.issues if i.kind == "dead"]
        self.assertEqual(dead, [(1, "*.py: every matching path is overridden by line(s) 2")])

    def test_rule_matching_nothing_is_dead(self):
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["dead"])
        self.assertIn("matches no tracked path", audit.issues[0].message)

    def test_partially_winning_rule_is_not_dead(self):
        audit = audit_codeowners("* @all\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported_not_dead(self):
        audit = audit_codeowners("*.py bad-owner\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertIn("bad-owner", audit.issues[0].message)

    def test_unowned_files_are_listed(self):
        content = "*.py @py\n"
        audit = audit_codeowners(content, ["a.py", "README.md", "./z/b.md", "a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "z/b.md"))
        self.assertFalse(audit.ok)

    def test_no_rules_leaves_everything_unowned(self):
        audit = audit_codeowners("# nothing\n", ["a", "b"])
        self.assertEqual(audit.unowned, ("a", "b"))
        self.assertEqual(audit.coverage, Fraction(0))


class TestCoverage(unittest.TestCase):
    def test_owner_counts_and_percentage_are_deterministic(self):
        content = "* @all\n*.py @py @all\n"
        paths = ["c.md", "b.py", "a.py", "d.txt"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(audit.owner_counts, {"@all": 4, "@py": 2})
        self.assertEqual(list(audit.owner_counts), ["@all", "@py"])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_partial_coverage_percentage(self):
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit.owner_counts, {"@py": 2})

    def test_empty_file_list_is_fully_covered(self):
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.owner_counts, {})
        self.assertEqual(audit.unowned, ())
        self.assertEqual([i.kind for i in audit.issues], ["dead"])


if __name__ == "__main__":
    unittest.main()
