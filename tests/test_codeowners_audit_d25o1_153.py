import unittest

from repo_ready.codeowners_audit_d25o1_153 import (
    ISSUE_INVALID_OWNER,
    ISSUE_SHADOWED,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestParsing(unittest.TestCase):
    def test_comment_lines_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_after_pattern_without_owners_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.md #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_starts_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @docs-team\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(pattern_matches(rules[0].pattern, "#notes"))

    def test_path_normalization(self) -> None:
        self.assertEqual(normalize_path("./src/a.py"), "src/a.py")
        self.assertEqual(normalize_path("/src/a.py"), "src/a.py")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @py-team\nsrc/core.py @core\n")
        self.assertEqual(resolve_owners(rules, "src/core.py"), ("@core",))
        self.assertEqual(resolve_owners(rules, "src/util.py"), ("@py-team",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @everyone\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib/x.c"), ())

    def test_invalid_owner_rule_is_skipped_when_resolving(self) -> None:
        rules = parse_codeowners("* @everyone\n*.py @not_valid_handle_!\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@everyone",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "a/b/c.js"))
        self.assertTrue(pattern_matches("docs", "x/docs/readme.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.bin"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.bin"))

    def test_middle_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "vendor/docs/api/index.md"))

    def test_directory_pattern_without_leading_slash_is_unanchored(self) -> None:
        self.assertTrue(pattern_matches("build/", "pkg/build/out.bin"))
        self.assertFalse(pattern_matches("build/", "build.txt"))

    def test_final_star_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/build-app/troubleshooting.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("docs/**", "docs/a/b/c.md"))
        self.assertTrue(pattern_matches("**/secrets.txt", "a/b/secrets.txt"))
        self.assertTrue(pattern_matches("a/**/z.py", "a/z.py"))
        self.assertTrue(pattern_matches("a/**/z.py", "a/x/y/z.py"))
        self.assertFalse(pattern_matches("a/**/z.py", "b/a/z.py"))

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "x/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "x/file12.txt"))
        self.assertFalse(pattern_matches("src/*.py", "src/sub/a.py"))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.py @py-team\nsrc/*.py @core\n"
        audit = audit_codeowners(content, ["src/a.py", "src/b.py"])
        shadowed = [i for i in audit.issues if i.kind == ISSUE_SHADOWED]
        self.assertEqual([i.line for i in shadowed], [1])
        self.assertIn("overridden by line(s) 2", shadowed[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "*.py @py-team\nsrc/*.py @core\n"
        audit = audit_codeowners(content, ["src/a.py", "tools/t.py"])
        self.assertEqual([i for i in audit.issues if i.kind == ISSUE_SHADOWED], [])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["README.md"])
        self.assertEqual(audit.issues, ())

    def test_unowned_files_are_listed(self) -> None:
        content = "docs/ @docs-team\n"
        audit = audit_codeowners(content, ["docs/a.md", "src/main.py", "src/main.py"])
        self.assertEqual(audit.owned, ("docs/a.md",))
        self.assertEqual(audit.unowned, ("src/main.py",))
        self.assertFalse(audit.ok)

    def test_cleared_file_is_unowned(self) -> None:
        audit = audit_codeowners("* @all\nvendor/\n", ["vendor/x.c", "app.py"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("app.py",))

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.py @bad-owner-\n", ["a.py"])
        invalid = [i for i in audit.issues if i.kind == ISSUE_INVALID_OWNER]
        self.assertEqual([i.line for i in invalid], [2])
        self.assertIn("@bad-owner-", invalid[0].message)

    def test_invalid_owner_rule_does_not_shadow_earlier_rule(self) -> None:
        audit = audit_codeowners("* @ok\n*.py not-an-owner\n", ["a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual([i.kind for i in audit.issues], [ISSUE_INVALID_OWNER])


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ["@octocat", "@my-org/core-team", "dev@example.com", "@a"]:
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ["octocat", "@-bad", "@bad-", "@a--b", "@org/", "@", "x@y"]:
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))


class TestCoverageAndCounts(unittest.TestCase):
    def test_coverage_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.py", "d.md"])
        self.assertEqual(audit.coverage_percent, 75.0)

    def test_coverage_is_100_without_tracked_paths(self) -> None:
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)

    def test_owner_file_counts_are_sorted_and_count_multi_owner_files(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n"
        audit = audit_codeowners(content, ["a.py", "b.py", "c.md"])
        self.assertEqual(
            audit.owner_file_counts,
            {"@alpha": 2, "@beta": 2, "@zeta": 1},
        )
        self.assertEqual(list(audit.owner_file_counts), ["@alpha", "@beta", "@zeta"])

    def test_audit_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n/src/ @c\n"
        first = audit_codeowners(content, ["src/x.py", "a.md", "b.py", "src/x.py"])
        second = audit_codeowners(content, ["b.py", "src/x.py", "a.md"])
        self.assertEqual(first, second)
        self.assertEqual(first.owned, ("a.md", "b.py", "src/x.py"))


if __name__ == "__main__":
    unittest.main()
