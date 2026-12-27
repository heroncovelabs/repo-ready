import unittest

from repo_ready.codeowners_audit_d27o10c_071 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                Rule(3, "*.py", ("@py-team",)),
                Rule(4, "docs/", ("@org/docs", "dev@example.com")),
                Rule(5, "\\#notes", ("@me",)),
                Rule(6, "/empty", ()),
            ),
        )

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("# only a comment\n\n"), ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_invalid_owner_detected_on_rule(self) -> None:
        rule = parse_codeowners("*.md nope\n")[0]
        self.assertEqual(rule.invalid_owners, ("nope",))
        self.assertFalse(rule.is_valid)

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-a"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))
        self.assertFalse(is_valid_owner(""))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "web/app/index.js"))
        self.assertTrue(match_pattern("README.md", "docs/README.md"))
        self.assertFalse(match_pattern("*.js", "web/app/index.ts"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("/docs/*", "src/docs/a.md"))
        self.assertTrue(match_pattern("src/*.py", "src/x.py"))
        self.assertFalse(match_pattern("src/*.py", "pkg/src/x.py"))

    def test_leading_slash_on_path_is_ignored(self) -> None:
        self.assertTrue(match_pattern("/docs/", "/docs/a.md"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/deep/file.md"))
        self.assertTrue(match_pattern("docs", "docs/file.md"))
        self.assertFalse(match_pattern("docs/", "docs_other/file.md"))

    def test_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("/a*b", "a/xb"))
        self.assertTrue(match_pattern("/a*b", "axyzb"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "d/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "d/file12.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("apps/**/config.yml", "apps/a/b/config.yml"))
        self.assertTrue(match_pattern("apps/**/config.yml", "apps/config.yml"))
        self.assertTrue(match_pattern("apps/**", "apps/x/y"))

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "a/#notes"))

    def test_empty_pattern_rejected(self) -> None:
        with self.assertRaises(ValueError):
            match_pattern("   ", "a.txt")

    def test_invalid_paths_rejected(self) -> None:
        for bad in ("", "docs/", "./"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    match_pattern("*", bad)


class TestAuditPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        result = audit_codeowners(content, ["README.md", "app.js", "web/x.css"])
        self.assertEqual(result["owners"], {"@default": 1, "@js": 1, "@web": 1})
        self.assertEqual(result["owned"], ["README.md", "app.js", "web/x.css"])
        self.assertEqual(result["unowned"], [])
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_later_rule_overrides_earlier_for_same_file(self) -> None:
        content = "/src/ @first\n/src/app.py @second\n"
        result = audit_codeowners(content, ["src/app.py", "src/other.py"])
        self.assertEqual(result["owners"], {"@first": 1, "@second": 1})
        self.assertEqual(result["dead_rules"], [])

        shadowed = "/src/app.py @first\n/src/app.py @second\n"
        result = audit_codeowners(shadowed, ["src/app.py"])
        self.assertEqual(result["owners"], {"@second": 1})
        self.assertEqual(
            result["dead_rules"], [{"line": 1, "pattern": "/src/app.py"}]
        )

    def test_empty_owner_rule_makes_files_unowned(self) -> None:
        content = "* @team\n/vendor/\n"
        result = audit_codeowners(content, ["vendor/lib.py", "main.py"])
        self.assertEqual(result["unowned"], ["vendor/lib.py"])
        self.assertEqual(result["owned"], ["main.py"])
        self.assertEqual(result["coverage_percent"], 50.0)


class TestAuditDeadRulesAndInvalid(unittest.TestCase):
    def test_dead_rule_when_fully_shadowed(self) -> None:
        content = "/docs/ @docs\n* @all\n"
        result = audit_codeowners(content, ["docs/a.md"])
        self.assertEqual(result["dead_rules"], [{"line": 1, "pattern": "/docs/"}])
        self.assertFalse(result["ok"])

    def test_rule_matching_no_files_is_not_dead(self) -> None:
        result = audit_codeowners("/nothing/ @x\n", ["a.py"])
        self.assertEqual(result["dead_rules"], [])

    def test_invalid_owner_rule_ignored_for_resolution(self) -> None:
        content = "* @team\n*.py notanowner\n"
        result = audit_codeowners(content, ["a.py"])
        self.assertEqual(result["owners"], {"@team": 1})
        self.assertEqual(
            result["invalid_owners"],
            [{"line": 2, "pattern": "*.py", "owner": "notanowner"}],
        )
        self.assertEqual(result["dead_rules"], [])
        self.assertFalse(result["ok"])

    def test_invalid_owners_reported_per_token(self) -> None:
        content = "* @ok bad1 bad2@ @team/\n"
        result = audit_codeowners(content, ["x"])
        owners = [item["owner"] for item in result["invalid_owners"]]
        self.assertEqual(owners, ["bad1", "bad2@", "@team/"])


class TestAuditCoverage(unittest.TestCase):
    def test_no_files_is_full_coverage(self) -> None:
        result = audit_codeowners("* @a\n", [])
        self.assertEqual(
            result,
            {
                "files_total": 0,
                "owners": {},
                "owner_counts": [],
                "owned": [],
                "unowned": [],
                "unowned_paths": [],
                "dead_rules": [],
                "invalid_owners": [],
                "coverage_percent": 100.0,
                "ok": True,
            },
        )

    def test_no_rules_leaves_everything_unowned(self) -> None:
        result = audit_codeowners("", ["a.py", "b.py"])
        self.assertEqual(result["unowned"], ["a.py", "b.py"])
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertFalse(result["ok"])

    def test_duplicates_counted_once(self) -> None:
        result = audit_codeowners("* @a\n", ["x.py", "/x.py", "./x.py"])
        self.assertEqual(result["files_total"], 1)
        self.assertEqual(result["owners"], {"@a": 1})

    def test_per_owner_counts_are_sorted_and_exact(self) -> None:
        content = "* @zed\n/api/ @team-api\n/api/v1/ @api-lead @zed\n"
        files = ["README.md", "api/x.py", "api/v1/a.py", "api/v1/b.py"]
        result = audit_codeowners(content, files)
        self.assertEqual(
            result["owner_counts"],
            [
                {"owner": "@api-lead", "files": 2},
                {"owner": "@team-api", "files": 1},
                {"owner": "@zed", "files": 3},
            ],
        )
        self.assertEqual(
            result["owners"], {"@api-lead": 2, "@team-api": 1, "@zed": 3}
        )
        self.assertEqual(
            result["owned"], ["README.md", "api/v1/a.py", "api/v1/b.py", "api/x.py"]
        )
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_coverage_percent_rounded_to_two_decimals(self) -> None:
        content = "/owned/ @o\n"
        files = ["owned/a", "free/b", "free/c"]
        result = audit_codeowners(content, files)
        self.assertEqual(result["owned"], ["owned/a"])
        self.assertEqual(result["unowned"], ["free/b", "free/c"])
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_unowned_files_listed_sorted(self) -> None:
        result = audit_codeowners("/a/ @x\n", ["z.py", "a/1", "m.py"])
        self.assertEqual(result["unowned"], ["m.py", "z.py"])
        self.assertEqual(result["unowned_paths"], ["m.py", "z.py"])
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_ownerless_rule_overriding_owned_rule_makes_file_unowned(self) -> None:
        content = "/docs/ @docs\n/docs/x.md\n"
        result = audit_codeowners(content, ["docs/x.md", "docs/y.md"])
        self.assertEqual(result["unowned"], ["docs/x.md"])
        self.assertEqual(result["owned"], ["docs/y.md"])
        self.assertEqual(result["owners"], {"@docs": 1})
        self.assertEqual(result["dead_rules"], [])

    def test_ownerless_rule_matching_only_overridden_files_is_dead(self) -> None:
        content = "/docs/x.md @docs\n/docs/*\n"
        result = audit_codeowners(content, ["docs/x.md"])
        self.assertEqual(result["unowned"], ["docs/x.md"])
        self.assertEqual(result["owned"], [])
        self.assertEqual(result["dead_rules"], [{"line": 1, "pattern": "/docs/x.md"}])

    def test_double_star_in_middle_and_trailing_double_star(self) -> None:
        content = "/a/**/b.txt @mid\n/c/** @tail\n"
        result = audit_codeowners(content, ["a/b.txt", "a/x/y/b.txt", "c/d/e", "a/c"])
        self.assertEqual(result["owned"], ["a/b.txt", "a/x/y/b.txt", "c/d/e"])
        self.assertEqual(result["unowned"], ["a/c"])
        self.assertEqual(result["owners"], {"@mid": 2, "@tail": 1})

    def test_invalid_file_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["docs/"])
        with self.assertRaises(TypeError):
            audit_codeowners("* @a\n", [3])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
