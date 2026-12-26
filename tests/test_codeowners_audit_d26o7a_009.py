import unittest

from repo_ready.codeowners_audit_d26o7a_009 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        parsed = parse_codeowners("# header\n\n   # indented\n*.py @dev\n")
        self.assertEqual(len(parsed.rules), 1)
        self.assertEqual(parsed.rules[0].line_no, 4)
        self.assertEqual(parsed.rules[0].owners, ("@dev",))
        self.assertEqual(parsed.issues, ())

    def test_inline_comment_is_stripped(self) -> None:
        parsed = parse_codeowners("docs/ @docs-team  # docs owners\n")
        self.assertEqual(parsed.rules[0].owners, ("@docs-team",))

    def test_rule_without_owners_is_valid_and_unowned(self) -> None:
        parsed = parse_codeowners("/vendor/\n")
        self.assertEqual(len(parsed.rules), 1)
        self.assertEqual(parsed.rules[0].owners, ())

    def test_invalid_owner_is_reported_and_rule_dropped(self) -> None:
        parsed = parse_codeowners("*.py notanowner\n*.md @ok\n")
        self.assertEqual(len(parsed.rules), 1)
        self.assertEqual(parsed.rules[0].pattern, "*.md")
        self.assertEqual(len(parsed.issues), 1)
        self.assertEqual(parsed.issues[0].line_no, 1)
        self.assertIn("notanowner", parsed.issues[0].message)

    def test_empty_text_gives_no_rules(self) -> None:
        parsed = parse_codeowners("")
        self.assertEqual(parsed.rules, ())
        self.assertEqual(parsed.issues, ())

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octo-cat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octo"))
        self.assertFalse(is_valid_owner("@"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner(""))


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("docs", "docs"))
        self.assertTrue(pattern_matches("docs", "a/b/docs/readme.md"))
        self.assertFalse(pattern_matches("docs", "mydocs/readme.md"))

    def test_anchored_name_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/docs/", "docs/readme.md"))
        self.assertFalse(pattern_matches("/docs/", "src/docs/readme.md"))
        self.assertTrue(pattern_matches("src/app", "src/app/main.py"))
        self.assertFalse(pattern_matches("src/app", "lib/src/app/main.py"))

    def test_star_stays_in_one_segment(self) -> None:
        self.assertTrue(pattern_matches("src/*.py", "src/a.py"))
        self.assertFalse(pattern_matches("src/*.py", "src/x/a.py"))

    def test_double_star_crosses_segments(self) -> None:
        self.assertTrue(pattern_matches("src/**/*.py", "src/a.py"))
        self.assertTrue(pattern_matches("src/**/*.py", "src/x/y/a.py"))
        self.assertTrue(pattern_matches("a/**/b", "a/b"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/b"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))

    def test_unanchored_glob_matches_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))
        self.assertFalse(pattern_matches("*.js", "web/app/main.jsx"))

    def test_blank_pattern_or_empty_path_does_not_match(self) -> None:
        self.assertFalse(pattern_matches("   ", "a.py"))
        self.assertFalse(pattern_matches("*", ""))

    def test_non_string_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            pattern_matches(1, "a.py")  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        parsed = parse_codeowners("* @everyone\n*.py @py-team\n/src/ @src\n")
        self.assertEqual(resolve_owners(parsed, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(parsed, "tool/a.py"), ("@py-team",))
        self.assertEqual(resolve_owners(parsed, "src/a.py"), ("@src",))

    def test_later_unowned_rule_removes_ownership(self) -> None:
        parsed = parse_codeowners("* @everyone\n/gen/\n")
        self.assertEqual(resolve_owners(parsed, "gen/out.py"), ())
        self.assertEqual(resolve_owners(parsed, "app.py"), ("@everyone",))

    def test_no_match_is_unowned(self) -> None:
        parsed = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners(parsed, "src/main.py"), ())


class TestAudit(unittest.TestCase):
    def test_owner_counts_coverage_and_unowned(self) -> None:
        text = "* @everyone\n/src/ @src @everyone\n"
        files = ["src/a.py", "src/b.py", "README.md", "docs/x.md"]
        result = audit_codeowners(text, files)
        self.assertEqual(result["total_files"], 4)
        self.assertEqual(result["owners"], {"@everyone": 4, "@src": 2})
        self.assertEqual(result["unowned"], [])
        self.assertEqual(result["coverage_pct"], 100.0)
        self.assertEqual(result["invalid_owners"], [])
        self.assertEqual(result["dead_rules"], [])

    def test_owners_by_file_lists_effective_owners(self) -> None:
        text = "* @everyone\n/src/ @src\n/gen/\n"
        result = audit_codeowners(text, ["src/a.py", "app.py", "gen/b.py"])
        self.assertEqual(
            result["owners_by_file"],
            {"app.py": ["@everyone"], "gen/b.py": [], "src/a.py": ["@src"]},
        )

    def test_unowned_files_reduce_coverage(self) -> None:
        text = "/src/ @src\n"
        files = ["src/a.py", "README.md"]
        result = audit_codeowners(text, files)
        self.assertEqual(result["owners"], {"@src": 1})
        self.assertEqual(result["unowned"], ["README.md"])
        self.assertEqual(result["coverage_pct"], 50.0)

    def test_unowned_rule_counts_as_unowned(self) -> None:
        text = "* @everyone\n/gen/\n"
        result = audit_codeowners(text, ["gen/a.py", "app.py"])
        self.assertEqual(result["unowned"], ["gen/a.py"])
        self.assertEqual(result["owners"], {"@everyone": 1})
        self.assertEqual(result["coverage_pct"], 50.0)

    def test_dead_rule_is_reported(self) -> None:
        # Line 1 matches a.py but line 2 always wins for every file.
        text = "*.py @py\n* @all\n"
        result = audit_codeowners(text, ["a.py"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["owners"], {"@all": 1})

    def test_invalid_owner_reported_and_not_applied(self) -> None:
        text = "/src/ bad-owner\n* @all\n"
        result = audit_codeowners(text, ["src/a.py"])
        self.assertEqual(len(result["invalid_owners"]), 1)
        self.assertEqual(result["invalid_owners"][0]["line"], 1)
        self.assertEqual(result["owners"], {"@all": 1})

    def test_empty_file_list_gives_full_coverage(self) -> None:
        result = audit_codeowners("* @all\n", [])
        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["coverage_pct"], 100.0)
        self.assertEqual(result["owners"], {})
        self.assertEqual(result["unowned"], [])

    def test_duplicate_files_counted_once_and_sorted(self) -> None:
        result = audit_codeowners("* @all\n", ["b.py", "a.py", "b.py"])
        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["owners"], {"@all": 2})

    def test_non_string_file_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_codeowners("* @all\n", ["a.py", 3])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
