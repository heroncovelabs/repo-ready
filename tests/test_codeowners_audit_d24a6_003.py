import unittest

from repo_ready.codeowners_audit_d24a6_003 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_blank_lines_and_inline_comments(self) -> None:
        content = "# header\n\n*.py @py-team  # python\n\\#notes @doc\n"
        self.assertEqual(
            parse_codeowners(content),
            (Rule(3, "*.py", ("@py-team",)), Rule(4, "\\#notes", ("@doc",))),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))

    def test_order_reversed_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.js"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.md not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out.o"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.o"))
        self.assertTrue(match_pattern("*.js", "web/static/app.js"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.o"))
        self.assertFalse(match_pattern("/build/", "pkg/build/out.o"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_only_pattern_does_not_match_file(self) -> None:
        self.assertFalse(match_pattern("build/", "build"))
        self.assertTrue(match_pattern("build", "build"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/setup.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(match_pattern("assets/**", "assets/img/logo.png"))

    def test_question_mark_matches_single_non_slash_char(self) -> None:
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("v?.txt", "v10.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "*.py @py",  # 1: shadowed by line 3 for every .py file
            "*.go @go",  # 2: matches nothing
            "/src/ @src @org/core",  # 3
            "/vendor/",  # 4: explicitly unowned
            "*.md bad-handle",  # 5: invalid, ignored
        ]
    )
    FILES = ["src/app.py", "src/util.py", "vendor/lib.js", "README.md", "src/app.py"]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.CONTENT, self.FILES)

    def test_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": (),
                "src/app.py": ("@src", "@org/core"),
                "src/util.py": ("@src", "@org/core"),
                "vendor/lib.js": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "vendor/lib.js"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(1, "*.py", "shadowed"), DeadRule(2, "*.go", "unmatched")),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(5, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@org/core": 2, "@src": 2})
        self.assertEqual(list(self.report.owner_counts), ["@org/core", "@src"])
        self.assertEqual(self.report.coverage_percent, 50.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_codeowners("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
