import unittest

from repo_ready.codeowners_audit_d27o9b_021 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self):
        rules = parse_codeowners("# header\n\n   \n*.py @py-owner\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self):
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_whitespace_keeps_hash_in_pattern(self):
        rules = parse_codeowners("docs#x @owner\n")
        self.assertEqual(rules[0].pattern, "docs#x")

    def test_rule_without_owners_is_parsed_with_no_owners(self):
        rules = parse_codeowners("/vendor/\n")
        self.assertEqual(rules[0].owners, ())

    def test_file_order_is_preserved(self):
        rules = parse_codeowners("* @a\n/x @b\n")
        self.assertEqual([r.line for r in rules], [1, 2])


class TestOwnerValidation(unittest.TestCase):
    def test_user_team_and_email_are_valid(self):
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))

    def test_invalid_handles_are_reported(self):
        for token in ["js-owner", "@", "@-bad", "@bad-", "@a/", "@too-long-" + "a" * 40]:
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_invalid_owner_is_reported_by_audit(self):
        report = audit_codeowners("*.js js-owner @ok\n", ["a.js"])
        kinds = [(i.kind, i.line) for i in report.issues]
        self.assertEqual(kinds, [("invalid-owner", 1)])

    def test_rule_with_invalid_owner_is_skipped_in_resolution(self):
        text = "* @fallback\n*.js not-a-handle\n"
        report = audit_codeowners(text, ["a.js"])
        self.assertEqual(report.file_owners["a.js"], ("@fallback",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self):
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        _, owners = resolve_owners(rules, "src/app.py")
        self.assertEqual(owners, ("@src",))

    def test_earlier_rule_applies_when_later_does_not_match(self):
        rules = parse_codeowners("* @all\n*.py @py\n")
        _, owners = resolve_owners(rules, "README.md")
        self.assertEqual(owners, ("@all",))

    def test_later_rule_overrides_earlier_for_same_file(self):
        rules = parse_codeowners("/docs/ @first\n/docs/guide.md @second\n")
        _, owners = resolve_owners(rules, "docs/guide.md")
        self.assertEqual(owners, ("@second",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_with_slash_is_anchored_to_root(self):
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "src/build/out.txt"))

    def test_middle_slash_also_anchors(self):
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/index.md"))

    def test_pattern_without_slash_matches_at_any_depth(self):
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "src/pkg/build/out.txt"))

    def test_glob_does_not_cross_directories(self):
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/deep/a.md"))

    def test_double_star_spans_directories(self):
        self.assertTrue(pattern_matches("a/**/b", "a/b"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b"))
        self.assertTrue(pattern_matches("**/foo", "x/y/foo"))

    def test_question_mark_matches_one_character(self):
        self.assertTrue(pattern_matches("file?.txt", "dir/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "dir/file12.txt"))

    def test_trailing_slash_is_directory_only(self):
        self.assertTrue(pattern_matches("docs/", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))

    def test_leading_dot_slash_and_slash_are_normalised(self):
        self.assertTrue(pattern_matches("/src/x.py", "./src/x.py"))
        self.assertTrue(pattern_matches("/src/x.py", "/src/x.py"))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self):
        text = "*.py @first\n/a.py @second\n*.py @last\n"
        report = audit_codeowners(text, ["a.py", "pkg/b.py"])
        shadowed = [i.line for i in report.issues if i.kind == "shadowed"]
        self.assertEqual(shadowed, [1, 2])

    def test_rule_matching_no_file_is_dead(self):
        report = audit_codeowners("/missing/ @nobody-home\n", ["src/a.py"])
        self.assertEqual([(i.kind, i.line) for i in report.issues], [("dead", 1)])

    def test_partly_effective_rule_is_not_reported(self):
        text = "*.py @py\n*.md @docs\n"
        report = audit_codeowners(text, ["a.py", "README.md"])
        self.assertEqual(report.issues, ())


class TestUnownedAndCoverage(unittest.TestCase):
    def test_files_without_matching_rule_are_unowned(self):
        report = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.owned, ("src/a.py",))

    def test_rule_without_owners_makes_matching_files_unowned(self):
        text = "* @all\n/vendor/\n"
        report = audit_codeowners(text, ["vendor/lib.js", "app.js"])
        self.assertEqual(report.unowned, ("vendor/lib.js",))

    def test_owner_counts_are_sorted_and_per_file(self):
        text = "* @zed\n/src/ @alpha @zed\n"
        report = audit_codeowners(text, ["src/a.py", "src/b.py", "README.md"])
        self.assertEqual(report.owner_counts, (("@alpha", 2), ("@zed", 3)))

    def test_coverage_percentage(self):
        text = "/src/ @src\n"
        report = audit_codeowners(text, ["src/a.py", "src/b.py", "x.md", "y.md"])
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_100_for_empty_file_list(self):
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_file_list_is_deduplicated_and_sorted(self):
        report = audit_codeowners("* @all\n", ["b.py", "a.py", "./a.py", "b.py"])
        self.assertEqual(report.owned, ("a.py", "b.py"))
        self.assertEqual(report.owner_counts, (("@all", 2),))

    def test_output_is_deterministic(self):
        text = "* @a @b\n/x/ @c\n"
        files = ["x/1", "y/2", "z.md"]
        first = audit_codeowners(text, files)
        second = audit_codeowners(text, list(reversed(files)))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
