import unittest

from repo_ready.codeowners_audit_d25o3_057 import (
    CodeownersError,
    CodeownersRule,
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        text = "# header\n\n   \n*.py @alice # inline note\n# trailing\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [CodeownersRule(pattern="*.py", owners=("@alice",), line=4)],
        )

    def test_multiple_owners_kept_in_order(self) -> None:
        rules = parse_codeowners("/src/ @org/core alice@example.com\n")
        self.assertEqual(rules[0].owners, ("@org/core", "alice@example.com"))
        self.assertEqual(rules[0].pattern, "/src/")

    def test_empty_text_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), [])
        self.assertEqual(parse_codeowners("# only comments\n"), [])

    def test_pattern_without_owner_is_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            parse_codeowners("*.py\n")

    def test_non_string_text_is_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@alice"))
        self.assertTrue(is_valid_owner("@org/team-one"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("alice"))
        self.assertFalse(is_valid_owner("user@example"))
        self.assertFalse(is_valid_owner(""))


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "a/b/c.js"))
        self.assertTrue(match_pattern("*.js", "c.js"))
        self.assertFalse(match_pattern("*.js", "c.jsx"))

    def test_unanchored_directory_name_matches_nested(self) -> None:
        self.assertTrue(match_pattern("docs/", "a/docs/x.md"))
        self.assertFalse(match_pattern("docs/", "a/mydocs/x.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/x.md"))
        self.assertFalse(match_pattern("/docs/", "a/docs/x.md"))
        self.assertTrue(match_pattern("/*.md", "README.md"))
        self.assertFalse(match_pattern("/*.md", "a/README.md"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("docs/*.md", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*.md", "x/docs/a.md"))

    def test_star_does_not_cross_segments(self) -> None:
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))
        self.assertTrue(match_pattern("src/*.py", "src/mod.py"))

    def test_double_star_crosses_segments(self) -> None:
        self.assertTrue(match_pattern("apps/**/test", "apps/test"))
        self.assertTrue(match_pattern("apps/**/test", "apps/a/b/test/x.py"))
        self.assertFalse(match_pattern("apps/**/test", "apps/testing/x.py"))

    def test_leading_double_star_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("**/logs", "logs"))
        self.assertTrue(match_pattern("**/logs", "app/server/logs/x.txt"))
        self.assertFalse(match_pattern("**/logs", "app/logsx/x.txt"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_directory_rule_covers_files_beneath(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out/app.bin"))
        self.assertTrue(match_pattern("/build", "build"))

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            match_pattern("", "a.py")
        with self.assertRaises(CodeownersError):
            match_pattern("*.py", "")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners(
            "*       @everyone\n"
            "*.py    @py-team\n"
            "/src/   @src-team\n"
        )
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@src-team",))
        self.assertEqual(effective_owners(rules, "tools/run.py"), ("@py-team",))
        self.assertEqual(effective_owners(rules, "README.md"), ("@everyone",))

    def test_unowned_when_no_rule_matches(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertIsNone(effective_owners(rules, "src/app.py"))


class TestAudit(unittest.TestCase):
    def test_counts_coverage_and_unowned(self) -> None:
        text = "*.py @alice\n/docs/ @bob @alice\n"
        files = ["src/a.py", "docs/guide.md", "README.md", "src/b.py"]
        result = audit_codeowners(text, files)
        self.assertEqual(result["files_total"], 4)
        self.assertEqual(result["owned"], 3)
        self.assertEqual(result["unowned"], ["README.md"])
        self.assertEqual(result["coverage_percent"], 75.0)
        self.assertEqual(result["owner_counts"], {"@alice": 3, "@bob": 1})
        self.assertEqual(
            result["owners"],
            {
                "docs/guide.md": ("@bob", "@alice"),
                "src/a.py": ("@alice",),
                "src/b.py": ("@alice",),
            },
        )
        self.assertEqual(result["dead_rules"], [])
        self.assertEqual(result["invalid_owners"], [])

    def test_no_files_gives_zero_coverage(self) -> None:
        result = audit_codeowners("*.py @alice\n", [])
        self.assertEqual(result["files_total"], 0)
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["unowned"], [])

    def test_duplicate_files_are_counted_once(self) -> None:
        result = audit_codeowners("*.py @alice\n", ["a.py", "a.py"])
        self.assertEqual(result["files_total"], 1)
        self.assertEqual(result["owner_counts"], {"@alice": 1})

    def test_unowned_only_when_nothing_matches(self) -> None:
        result = audit_codeowners("*.py @alice\n", ["notes.txt"])
        self.assertEqual(result["unowned"], ["notes.txt"])
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["owner_counts"], {})

    def test_shadowed_rule_is_dead(self) -> None:
        text = "*.py @first\n*.md @docs\n*.py @second\n"
        result = audit_codeowners(text, ["a.py"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["owners"], {"a.py": ("@second",)})

    def test_invalid_owner_is_reported_with_line(self) -> None:
        text = "*.py @alice\n*.md @-bad\n"
        result = audit_codeowners(text, ["a.md"])
        self.assertEqual(
            result["invalid_owners"], [{"line": 2, "owner": "@-bad"}]
        )

    def test_invalid_file_path_is_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            audit_codeowners("*.py @alice\n", ["ok.py", ""])


if __name__ == "__main__":
    unittest.main()
