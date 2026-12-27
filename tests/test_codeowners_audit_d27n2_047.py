import unittest

from repo_ready.codeowners_audit_d27n2_047 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def kinds(report) -> list[tuple[int, str]]:
    return [(issue.line, issue.kind) for issue in report.issues]


class TestParse(unittest.TestCase):
    def test_skips_blank_lines_and_full_line_comments(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team\n")
        self.assertEqual(rules, (Rule(3, "*.py", ("@py-team",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_pattern_leaves_rule_unowned(self) -> None:
        rules = parse_codeowners("docs/ # nobody yet\n")
        self.assertEqual(rules, (Rule(1, "docs/", ()),))

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_named_twice_counts_each_file_once(self) -> None:
        report = audit_codeowners("* @a @a\n", ["x.py", "y/z.py"])
        self.assertEqual(report.owner_counts, (("@a", 2),))
        self.assertEqual(owners_of("* @a @a\n", "x.py"), ("@a",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_later_rule_overrides_earlier_even_when_less_specific(self) -> None:
        content = "/src/app.py @specific\n* @catch-all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@catch-all",))

    def test_empty_owner_rule_unowns_path(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_slash_free_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.log", "a/b/c.log"))
        self.assertTrue(match_pattern("build", "a/build/out.bin"))

    def test_pattern_with_inner_slash_is_anchored_at_root(self) -> None:
        self.assertTrue(match_pattern("docs/guide.md", "docs/guide.md"))
        self.assertFalse(match_pattern("docs/guide.md", "x/docs/guide.md"))

    def test_leading_slash_anchors_single_name(self) -> None:
        self.assertTrue(match_pattern("/Makefile", "Makefile"))
        self.assertFalse(match_pattern("/Makefile", "tools/Makefile"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b/c.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_star_segment_owns_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/build/troubleshoot.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs/", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("apps/**", "apps/web/index.ts"))
        self.assertFalse(match_pattern("apps/**", "apps"))

    def test_question_mark_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("a?b", "a/b"))

    def test_path_is_normalized_before_matching(self) -> None:
        self.assertEqual(normalize_path("./src\\app.py"), "src/app.py")
        with self.assertRaises(ValueError):
            normalize_path("../outside")
        with self.assertRaises(ValueError):
            normalize_path("/abs/path")


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@octocat", "@my-org/team_x", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@", "@org/", "not an email@", "@a" * 40):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_invalid_owner_reported_and_rule_skipped_when_resolving(self) -> None:
        content = "* @team\n*.py octocat\n"
        report = audit_codeowners(content, ["app.py"])
        self.assertEqual(kinds(report), [(2, "invalid-owner")])
        self.assertEqual(report.owned, ("app.py",))
        self.assertEqual(owners_of(content, "app.py"), ("@team",))


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_is_reported(self) -> None:
        report = audit_codeowners("/src/ @old\n* @new\n", ["src/a.py", "src/b.py"])
        self.assertEqual(kinds(report), [(1, "shadowed")])

    def test_partially_overridden_rule_is_not_shadowed(self) -> None:
        report = audit_codeowners("*.py @py\n/src/ @src\n", ["src/a.py", "tool.py"])
        self.assertEqual(kinds(report), [])

    def test_unmatched_rule_is_reported(self) -> None:
        report = audit_codeowners("/missing/ @nobody-here\n", ["src/a.py"])
        self.assertEqual(kinds(report), [(1, "unmatched")])
        self.assertEqual(report.dead_rule_lines, (1,))

    def test_clean_file_has_no_issues(self) -> None:
        report = audit_codeowners("* @team\n", ["a.py"])
        self.assertTrue(report.issues == ())


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        report = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md", "src/a.py"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("README.md",))

    def test_file_under_unowned_rule_is_unowned(self) -> None:
        report = audit_codeowners("* @team\n/vendor/ \n", ["vendor/x.c", "app.c"])
        self.assertEqual(report.unowned, ("vendor/x.c",))
        self.assertEqual(report.owned, ("app.c",))

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @b-team @a-team\n*.md @docs\n"
        files = ["z.py", "a.md", "m.py"]
        first = audit_codeowners(content, files)
        second = audit_codeowners(content, list(reversed(files)))
        self.assertEqual(first.owner_counts, (("@a-team", 2), ("@b-team", 2), ("@docs", 1)))
        self.assertEqual(first, second)

    def test_coverage_percentage(self) -> None:
        report = audit_codeowners("/src/ @src\n", ["src/a.py", "src/b.py", "x", "y"])
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.total, 4)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_codeowners("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        report = audit_codeowners("* @team\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
