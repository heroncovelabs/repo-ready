import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_107 import (
    Rule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_blank_and_full_line_comments(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py\n   # indented\n")
        self.assertEqual(rules, (Rule(3, "*.py", ("@py",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_token_without_owner_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))

    def test_inline_comment_after_comment_token_is_ignored(self) -> None:
        rules = parse_codeowners("* @a # @b\n")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_duplicate_owner_collapsed_in_rule(self) -> None:
        rules = parse_codeowners("* @a @a\n")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_escaped_hash_pattern_is_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (Rule(1, "\\#notes", ("@me",)),))

    def test_line_numbers_count_skipped_lines(self) -> None:
        rules = parse_codeowners("# c\n\n* @a\n")
        self.assertEqual(rules[0].line, 3)


class TestValidOwner(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        for token in ("@octocat", "@org/team-name", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_rejects_malformed_handles(self) -> None:
        for token in ("@", "@-bad", "@bad-", "@org/", "@a" * 40, "plain"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_invalid_owner_reported_by_audit(self) -> None:
        report = audit_coverage("*.md @docs bad\n", ["a.md"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])
        self.assertEqual(report.issues[0].line, 1)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/app.py @app\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@app",))
        self.assertEqual(owners_of(content, "src/other.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_later_unrelated_rule_does_not_override(self) -> None:
        content = "*.py @py\n*.md @docs\n"
        self.assertEqual(owners_of(content, "a.py"), ("@py",))

    def test_empty_owner_rule_makes_path_unowned(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/x.js"), ())
        self.assertEqual(owners_of(content, "src/x.js"), ("@all",))

    def test_invalid_rule_is_skipped_when_resolving(self) -> None:
        content = "* @all\n*.py bad-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@all",))

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            owners_of("* @a\n", "/etc/passwd")


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("docs", "a/docs/x.md"))
        self.assertTrue(pattern_matches("*.log", "deep/er/x.log"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "src/build/out.txt"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/a.md"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/a.md"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/a/b.txt"))
        self.assertFalse(pattern_matches("build/", "build"))
        self.assertTrue(pattern_matches("logs/", "x/logs/y.txt"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertTrue(pattern_matches("/src/*.py", "src/a.py"))
        self.assertFalse(pattern_matches("/src/*.py", "src/sub/a.py"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/a.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(pattern_matches("apps/**", "apps/x/y/z.ts"))
        self.assertFalse(pattern_matches("apps/**", "other/apps.ts"))

    def test_question_mark_matches_single_char(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "d/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "d/file10.txt"))

    def test_escaped_hash_pattern_matches_literal_hash_file(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_reported(self) -> None:
        report = audit_coverage("*.py @py\n*.py @other\n", ["a.py", "b.py"])
        shadowed = [i for i in report.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1])

    def test_partially_shadowed_rule_not_reported(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "README.md"])
        self.assertEqual([i for i in report.issues if i.kind == "shadowed"], [])

    def test_rule_matching_no_tracked_path_not_reported(self) -> None:
        report = audit_coverage("*.rs @rust\n", ["a.py"])
        self.assertEqual(report.issues, ())

    def test_invalid_rule_not_reported_as_shadowed(self) -> None:
        report = audit_coverage("*.py @py\n*.py bad\n", ["a.py"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])
        self.assertEqual(report.issues[0].line, 2)


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_listed(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.owned, ("a.py",))
        self.assertEqual(report.unowned, ("b.txt", "c.txt"))
        self.assertFalse(report.ok)

    def test_paths_normalized_and_deduplicated(self) -> None:
        report = audit_coverage("* @a\n", ["./a.py", "a.py", "dir\\b.py"])
        self.assertEqual(report.owned, ("a.py", "dir/b.py"))
        self.assertEqual(normalize_path("x//y"), "x/y")
        with self.assertRaises(ValueError):
            normalize_path("../escape")

    def test_owner_counts_are_per_file_and_sorted(self) -> None:
        content = "* @zed @amy\n*.py @amy @team/core\n"
        report = audit_coverage(content, ["a.py", "b.py", "c.md"])
        self.assertEqual(report.owner_counts, {"@amy": 3, "@team/core": 2, "@zed": 1})
        self.assertEqual(list(report.owner_counts), ["@amy", "@team/core", "@zed"])

    def test_duplicate_owner_counts_file_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["x.txt"])
        self.assertEqual(report.owner_counts, {"@a": 1})

    def test_coverage_percent_is_exact(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.py", "c.md"])
        self.assertEqual(report.coverage_percent, Fraction(200, 3))

    def test_coverage_full_and_empty(self) -> None:
        self.assertEqual(audit_coverage("* @a\n", ["x"]).coverage_percent, 100)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100)
        self.assertEqual(audit_coverage("", ["x"]).coverage_percent, 0)

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_coverage(content, ["z.py", "a.md", "m.py"])
        second = audit_coverage(content, ["m.py", "z.py", "a.md"])
        self.assertEqual(first, second)
        self.assertEqual(first.owned, ("a.md", "m.py", "z.py"))
        self.assertEqual(first.unowned, ())
        self.assertEqual(first.owner_counts, {"@a": 1, "@b": 2})

    def test_ok_when_clean(self) -> None:
        self.assertTrue(audit_coverage("* @a\n", ["x.py"]).ok)


if __name__ == "__main__":
    unittest.main()
