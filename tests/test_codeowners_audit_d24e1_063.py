import unittest

from repo_ready.codeowners_audit_d24e1_063 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (OwnerRule(3, "*.py", ("@py",)), OwnerRule(4, "\\#notes", ("@docs",))),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @docs\n", "#notes"), ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.js"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py bad!handle\n", "a.py"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("docs", "docs/index.md"))
        self.assertTrue(match_pattern("docs", "pkg/docs/index.md"))
        self.assertTrue(match_pattern("*.md", "a/b/c.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/docs", "docs/index.md"))
        self.assertFalse(match_pattern("/docs", "pkg/docs/index.md"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("src/lib", "src/lib/a.py"))
        self.assertFalse(match_pattern("src/lib", "pkg/src/lib/a.py"))


class TestPatterns(unittest.TestCase):
    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out.o"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_star_and_question_do_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("/src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("/src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))
        self.assertTrue(match_pattern("a/**/b.txt", "a/b.txt"))
        self.assertTrue(match_pattern("a/**/b.txt", "a/x/y/b.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ("octocat", "@-bad", "@a--b", "@org/", "@" + "x" * 40):
            self.assertFalse(is_valid_owner(token), token)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @src @lead\n"
        "/docs/ not-a-handle\n"
        "/legacy/ @old\n"
        "/src/gen/\n"
    )
    PATHS = ["src/app.py", "src/gen/out.py", "README.md", "docs/a.md", "src/app.py", "tool.py"]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_owners_by_path_is_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": (),
                "docs/a.md": (),
                "src/app.py": ("@src", "@lead"),
                "src/gen/out.py": (),
                "tool.py": ("@py",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "docs/a.md", "src/gen/out.py"))

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(4, "/docs/", "not-a-handle"),))

    def test_dead_rules(self) -> None:
        rules = {rule.line: rule for rule in self.report.rules}
        self.assertEqual(self.report.dead_rules, (DeadRule(rules[5], "no-match"),))

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        report = audit_coverage("/src/a.py @a\n*.py @py\n/src/ @src\n", ["src/a.py", "b.py"])
        rules = report.rules
        self.assertEqual(report.dead_rules, (DeadRule(rules[0], "shadowed", (3,)),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@lead": 1, "@py": 1, "@src": 1})
        self.assertEqual(list(self.report.owner_file_counts), ["@lead", "@py", "@src"])
        self.assertEqual(self.report.coverage_percent, 40.0)

    def test_coverage_rounds_and_is_deterministic(self) -> None:
        paths = ["a.py", "b.py", "c.txt"]
        first = audit_coverage("*.py @py\n", paths)
        second = audit_coverage("*.py @py\n", reversed(paths))
        self.assertEqual(first, second)
        self.assertEqual(first.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
