import unittest

from repo_ready.codeowners_audit_d26o7a_057 import (
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_rules("# header\n\n*.py @py-team\n")
        self.assertEqual([r.pattern for r in rules], ["*.py"])
        self.assertEqual(rules[0].line, 3)

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_rules("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_tokens_are_not_reported_as_invalid(self) -> None:
        rules = parse_rules("*.js #not-an-owner @x\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_does_not_create_invalid_owner_issue(self) -> None:
        report = audit_coverage("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.owner_counts, (("@js-owner", 1),))

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_rules("\\#literal @owner\n")
        self.assertEqual(rules[0].pattern, "\\#literal")
        self.assertEqual(rules[0].owners, ("@owner",))

    def test_owner_validity(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_earlier_rule_never_overrides_later_one(self) -> None:
        content = "/src/ @late\n/src/ @early\n"
        self.assertEqual(owners_of(content, "src/x.txt"), ("@early",))

    def test_empty_owner_rule_clears_earlier_ownership(self) -> None:
        content = "* @team\nvendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "app.c"), ("@team",))

    def test_invalid_owner_rule_is_skipped_for_precedence(self) -> None:
        content = "* @team\n*.py notanowner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.log", "a/b/c.log"))
        self.assertTrue(match_pattern("build", "x/build"))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(match_pattern("docs/*.md", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*.md", "x/docs/a.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build"))
        self.assertFalse(match_pattern("/build", "x/build"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("/src/", "src/deep/file.py"))
        self.assertFalse(match_pattern("/src/", "src"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_double_star_crosses_directories(self) -> None:
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs"))

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            match_pattern("*.py", "../x.py")


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported_as_dead(self) -> None:
        report = audit_coverage("*.py @a\n*.py @b\n", ["x.py"])
        self.assertEqual([(line, kind) for line, kind, _ in report.issues], [(1, "shadowed")])

    def test_partly_winning_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @a\nx.py @b\n", ["x.py", "y.py"])
        self.assertEqual(report.issues, ())

    def test_invalid_owner_handle_is_reported(self) -> None:
        report = audit_coverage("*.py octocat\n", ["a.py"])
        self.assertEqual([(line, kind) for line, kind, _ in report.issues], [(1, "invalid-owner")])

    def test_unowned_files_are_listed(self) -> None:
        report = audit_coverage("/src/ @team\n", ["src/a.py", "docs/b.md"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("docs/b.md",))
        self.assertFalse(report.ok)

    def test_fully_owned_clean_audit_is_ok(self) -> None:
        self.assertTrue(audit_coverage("* @team\n", ["a", "b/c"]).ok)


class TestCoverageReport(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @bob\n"
        report = audit_coverage(content, ["b.py", "a.md", "c.py", "a.py"])
        self.assertEqual(
            report.owner_counts,
            (("@amy", 3), ("@bob", 3), ("@zed", 1)),
        )

    def test_owner_counts_ignore_unowned_files(self) -> None:
        report = audit_coverage("/src/ @team\n", ["src/a.py", "docs/b.md"])
        self.assertEqual(report.owner_counts, (("@team", 1),))

    def test_coverage_percentage_rounds_to_two_decimals(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/1", "b/2"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_full_coverage_is_one_hundred_percent(self) -> None:
        self.assertEqual(audit_coverage("* @x\n", ["a", "b"]).coverage_percent, 100.0)

    def test_empty_tracked_set_is_one_hundred_percent(self) -> None:
        report = audit_coverage("* @x\n", [])
        self.assertEqual((report.total_files, report.coverage_percent), (0, 100.0))

    def test_duplicate_paths_are_counted_once(self) -> None:
        report = audit_coverage("* @x\n", ["a.py", "a.py"])
        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.owner_counts, (("@x", 1),))


if __name__ == "__main__":
    unittest.main()
