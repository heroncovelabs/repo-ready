import unittest

from repo_ready.codeowners_audit_d25o5_145 import (
    INVALID_OWNER,
    SHADOWED_RULE,
    Rule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_full_line_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team\n   \n")
        self.assertEqual(rules, (Rule(3, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owners_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owners_gives_rule_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here @someone\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_text_is_not_reported_as_invalid_owner(self) -> None:
        report = audit_coverage("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.owned, ("a.js",))

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestOwnerHandles(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        for token in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_rejects_malformed_handles(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "not-an-email"):
            self.assertFalse(is_valid_owner(token), token)

    def test_invalid_owner_is_reported_with_line(self) -> None:
        report = audit_coverage("* @default\n*.md @docs not-an-owner\n", ["README.md"])
        self.assertEqual(len(report.issues), 1)
        issue = report.issues[0]
        self.assertEqual((issue.line, issue.kind), (2, INVALID_OWNER))
        self.assertIn("not-an-owner", issue.message)

    def test_line_with_invalid_owner_is_skipped_when_resolving(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("docs", "a/b/docs/x.md"))
        self.assertTrue(match_pattern("*.log", "a/b/x.log"))

    def test_pattern_with_slash_is_anchored_at_root(self) -> None:
        self.assertTrue(match_pattern("/docs/*.md", "docs/a.md"))
        self.assertFalse(match_pattern("/docs/*.md", "x/docs/a.md"))
        self.assertTrue(match_pattern("docs/api", "docs/api/v1.md"))
        self.assertFalse(match_pattern("docs/api", "x/docs/api/v1.md"))

    def test_leading_slash_anchors_single_name(self) -> None:
        self.assertTrue(match_pattern("/Makefile", "Makefile"))
        self.assertFalse(match_pattern("/Makefile", "sub/Makefile"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertFalse(match_pattern("/src/*.py", "src/pkg/mod.py"))
        self.assertTrue(match_pattern("/src/*.py", "src/mod.py"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("/docs/**", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("**/logs/*.txt", "x/y/logs/a.txt"))

    def test_trailing_slash_matches_directory_contents_only(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out/a.o"))
        self.assertTrue(match_pattern("build/", "pkg/build/a.o"))
        self.assertFalse(match_pattern("build/", "build"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        content = "/src/app.py @early\n* @default\n/src/ @team\n"
        report = audit_coverage(content, ["src/app.py"])
        kinds = [(i.line, i.kind) for i in report.issues]
        self.assertEqual(kinds, [(1, SHADOWED_RULE), (2, SHADOWED_RULE)])
        self.assertTrue(all(i.message.endswith("line(s) 3") for i in report.issues))

    def test_partly_shadowed_rule_is_not_dead(self) -> None:
        content = "*.py @py\n*.md @docs\n"
        report = audit_coverage(content, ["a.py", "b.md"])
        self.assertEqual(report.issues, ())

    def test_rule_with_no_matching_files_is_not_reported(self) -> None:
        report = audit_coverage("*.go @go\n", ["a.py"])
        self.assertEqual(report.issues, ())

    def test_shadowed_rule_with_invalid_owner_is_reported_only_as_invalid(self) -> None:
        content = "/src/app.py bad-owner\n* @default\n"
        report = audit_coverage(content, ["src/app.py"])
        self.assertEqual([i.kind for i in report.issues], [INVALID_OWNER])


class TestCoverage(unittest.TestCase):
    CONTENT = "* @default\n*.js @js @shared\n/docs/ @docs\n/vendor/\n"

    def test_unowned_files_are_listed(self) -> None:
        report = audit_coverage(self.CONTENT, ["vendor/lib.c", "src/a.py", "docs/x.md"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))
        self.assertEqual(report.owned, ("docs/x.md", "src/a.py"))

    def test_file_without_any_rule_is_unowned(self) -> None:
        report = audit_coverage("*.py @py\n", ["main.go", "a.py"])
        self.assertEqual(report.unowned, ("main.go",))
        self.assertEqual(report.owned, ("a.py",))

    def test_owner_counts_are_per_file_and_sorted(self) -> None:
        report = audit_coverage(self.CONTENT, ["src/a.py", "lib/b.js", "docs/x.md", "vendor/c.c"])
        self.assertEqual(
            report.owner_counts,
            {"@default": 1, "@docs": 1, "@js": 1, "@shared": 1},
        )
        self.assertEqual(list(report.owner_counts), sorted(report.owner_counts))

    def test_coverage_percentage(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.py", "c.go", "d.go"])
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "b.go", "c.go"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage(self.CONTENT, [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})

    def test_paths_are_deduplicated_and_normalized(self) -> None:
        report = audit_coverage("*.py @py\n", ["./a.py", "a.py", "/a.py"])
        self.assertEqual(report.owned, ("a.py",))
        self.assertEqual(normalize_path("./x\\y.py"), "x/y.py")

    def test_result_is_deterministic_regardless_of_input_order(self) -> None:
        files = ["z.py", "a.go", "m/n.py", "a.py"]
        first = audit_coverage("*.py @py\n", files)
        second = audit_coverage("*.py @py\n", list(reversed(files)))
        self.assertEqual(first, second)

    def test_ok_requires_no_issues_and_full_coverage(self) -> None:
        self.assertTrue(audit_coverage("* @default\n", ["a.py"]).ok)
        self.assertFalse(audit_coverage("*.py @py\n", ["a.go"]).ok)
        self.assertFalse(audit_coverage("*.py bad\n", ["a.py"]).ok)


if __name__ == "__main__":
    unittest.main()
