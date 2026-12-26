import unittest

from repo_ready.codeowners_audit_d26o8a_021 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_ignored(self) -> None:
        parsed = parse_codeowners("# header\n\n   # indented\n*.py @dev  # inline\n")
        self.assertEqual([r.pattern for r in parsed.rules], ["*.py"])
        self.assertEqual(parsed.rules[0].owners, ("@dev",))
        self.assertEqual(parsed.rules[0].line_no, 4)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_invalid_owner_reported(self) -> None:
        parsed = parse_codeowners("*.md @good not-an-owner\n")
        self.assertEqual(parsed.rules[0].owners, ("@good",))
        self.assertEqual(parsed.invalid_owners, ((1, "not-an-owner"),))

    def test_owner_handle_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-a"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner(""))
        self.assertFalse(is_valid_owner(None))  # type: ignore[arg-type]


class TestPrecedenceAndAnchoring(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.py @py\nsrc/app.py @app\n"
        result = audit_codeowners(text, ["src/app.py", "README.md", "lib/x.py"])
        self.assertEqual(result["owners"]["src/app.py"], ("@app",))
        self.assertEqual(result["owners"]["lib/x.py"], ("@py",))
        self.assertEqual(result["owners"]["README.md"], ("@everyone",))

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        result = audit_codeowners("docs @docs\n", ["docs/a.md", "x/docs/b.md", "docsx/c.md"])
        self.assertEqual(sorted(result["owners"]), ["docs/a.md", "x/docs/b.md"])
        self.assertEqual(result["unowned"], ["docsx/c.md"])

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        text = "/build @root-build\nsrc/gen @gen\n"
        result = audit_codeowners(text, ["build/out.bin", "pkg/build/out.bin", "src/gen/a.py", "pkg/src/gen/a.py"])
        self.assertEqual(result["owners"], {"build/out.bin": ("@root-build",), "src/gen/a.py": ("@gen",)})
        self.assertEqual(result["unowned"], ["pkg/build/out.bin", "pkg/src/gen/a.py"])

    def test_directory_pattern_matches_contents_only(self) -> None:
        text = "docs/ @docs\n"
        result = audit_codeowners(text, ["docs/a/b.md", "docs", "mydocs/x.md"])
        self.assertEqual(result["owners"], {"docs/a/b.md": ("@docs",)})
        self.assertEqual(result["unowned"], ["docs", "mydocs/x.md"])

    def test_double_star_crosses_directories(self) -> None:
        text = "**/logs/*.txt @ops\n"
        result = audit_codeowners(text, ["logs/a.txt", "x/y/logs/b.txt", "x/logs/c.log"])
        self.assertEqual(sorted(result["owners"]), ["logs/a.txt", "x/y/logs/b.txt"])
        self.assertEqual(result["unowned"], ["x/logs/c.log"])

    def test_single_star_does_not_cross_slash(self) -> None:
        text = "src/*.py @core\n"
        result = audit_codeowners(text, ["src/a.py", "src/sub/b.py"])
        self.assertEqual(result["owners"], {"src/a.py": ("@core",)})
        self.assertEqual(result["unowned"], ["src/sub/b.py"])

    def test_empty_owner_list_clears_ownership(self) -> None:
        text = "* @team\nvendor/\n"
        result = audit_codeowners(text, ["vendor/lib.js", "app.js"])
        self.assertEqual(result["unowned"], ["vendor/lib.js"])
        self.assertEqual(result["owners"], {"app.js": ("@team",)})


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_shadowed_rule_is_dead(self) -> None:
        text = "*.py @first\n*.py @second\n"
        result = audit_codeowners(text, ["a.py"])
        self.assertEqual(result["dead_rules"], [(1, "*.py")])
        self.assertEqual(result["owners"], {"a.py": ("@second",)})

    def test_rule_matching_no_file_is_dead(self) -> None:
        result = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(result["dead_rules"], [(1, "*.rs")])
        self.assertEqual(result["unowned"], ["a.py"])

    def test_no_dead_rules_when_all_win(self) -> None:
        result = audit_codeowners("*.py @py\n*.md @docs\n", ["a.py", "b.md"])
        self.assertEqual(result["dead_rules"], [])

    def test_invalid_pattern_reported_as_invalid(self) -> None:
        result = audit_codeowners("/ @x\n*.py @py\n", ["a.py"])
        self.assertEqual(result["invalid_owners"], [(1, "/")])
        self.assertEqual(result["owners"], {"a.py": ("@py",)})

    def test_invalid_owners_listed_sorted(self) -> None:
        result = audit_codeowners("*.py bad1 @ok\n*.md bad2\n", ["a.py"])
        self.assertEqual(result["invalid_owners"], [(1, "bad1"), (2, "bad2")])

    def test_unowned_files_listed(self) -> None:
        result = audit_codeowners("*.py @py\n", ["z.txt", "a.py", "m.md"])
        self.assertEqual(result["unowned"], ["m.md", "z.txt"])


class TestCountsAndCoverage(unittest.TestCase):
    def test_owner_counts_and_coverage(self) -> None:
        text = "*.py @py @shared\n*.md @docs\n"
        result = audit_codeowners(text, ["a.py", "b.py", "c.md", "d.txt"])
        self.assertEqual(result["owner_file_counts"], {"@docs": 1, "@py": 2, "@shared": 2})
        self.assertEqual(result["total_files"], 4)
        self.assertEqual(result["coverage_percent"], 75.0)

    def test_duplicates_counted_once(self) -> None:
        result = audit_codeowners("*.py @py\n", ["a.py", "a.py"])
        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["owner_file_counts"], {"@py": 1})
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_empty_file_list(self) -> None:
        result = audit_codeowners("*.py @py\n", [])
        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["unowned"], [])

    def test_coverage_rounding(self) -> None:
        result = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_malformed_files_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_codeowners("*.py @py\n", "a.py")
        with self.assertRaises(TypeError):
            audit_codeowners("*.py @py\n", [1])
        with self.assertRaises(ValueError):
            audit_codeowners("*.py @py\n", [""])
        with self.assertRaises(ValueError):
            audit_codeowners("*.py @py\n", ["/abs/a.py"])
        with self.assertRaises(ValueError):
            audit_codeowners("*.py @py\n", ["dir\\a.py"])


if __name__ == "__main__":
    unittest.main()
