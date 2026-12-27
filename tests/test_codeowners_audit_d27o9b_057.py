import unittest

from repo_ready.codeowners_audit_d27o9b_057 import (
    Rule,
    audit,
    effective_owners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_rules("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (Rule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_rules("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_with_invalid_looking_token_is_not_reported(self) -> None:
        rules = parse_rules("*.js @js-owner #not an owner @@@ bad/\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_pattern_without_owners_and_inline_comment(self) -> None:
        rules = parse_rules("/vendor/ # cleared on purpose\n")
        self.assertEqual(rules, (Rule(1, "/vendor/", ()),))

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_rule_with_invalid_owner_is_ignored_when_resolving(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build"))
        self.assertTrue(match_pattern("build", "a/b/build"))
        self.assertTrue(match_pattern("*.js", "a/b/c.js"))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(match_pattern("docs/guide.md", "docs/guide.md"))
        self.assertFalse(match_pattern("docs/guide.md", "x/docs/guide.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("/src/", "src/a/b.py"))
        self.assertFalse(match_pattern("/src/", "src"))  # the file named src is not a dir

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/start.md"))
        self.assertFalse(match_pattern("docs/*", "docs/build/trouble.md"))

    def test_star_and_question_do_not_cross_slashes(self) -> None:
        self.assertFalse(match_pattern("/a*c", "a/b/c"))
        self.assertTrue(match_pattern("/v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("/v?.txt", "v10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "build/logs/a"))
        self.assertTrue(match_pattern("apps/**", "apps/x/y/z.py"))
        self.assertFalse(match_pattern("**/logs", "catalogs/a"))

    def test_normalize_path(self) -> None:
        self.assertEqual(normalize_path("./a\\b.py"), "a/b.py")
        self.assertEqual(normalize_path("/a/b"), "a/b")


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        result = audit("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(result.owned, ("src/a.py",))
        self.assertEqual(result.unowned, ("README.md",))
        self.assertEqual(result.coverage_percent, 50.0)

    def test_file_matched_only_by_ownerless_rule_is_unowned(self) -> None:
        result = audit("* @all\n/vendor/\n", ["vendor/x.c", "main.c"])
        self.assertEqual(result.unowned, ("vendor/x.c",))
        self.assertEqual(result.owned, ("main.c",))

    def test_dead_rule_is_shadowed_by_later_rule(self) -> None:
        result = audit("/src/ @src\n/src/ @other\n", ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in result.issues], [(1, "shadowed")])

    def test_rule_matching_nothing_is_unmatched(self) -> None:
        result = audit("*.rs @rust\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in result.issues], [(1, "unmatched")])

    def test_rule_that_wins_somewhere_is_not_dead(self) -> None:
        result = audit("* @all\n/src/ @src\n", ["src/a.py", "b.md"])
        self.assertEqual(result.issues, ())

    def test_invalid_owner_is_reported_and_rule_not_counted_as_dead(self) -> None:
        result = audit("* @ok\n*.md @docs bad-handle\n", ["a.md"])
        kinds = [(i.line, i.kind) for i in result.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertEqual(result.owners_by_path["a.md"], ("@ok",))

    def test_inline_comment_produces_no_invalid_owner_issue(self) -> None:
        result = audit("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(result.issues, ())
        self.assertEqual(result.owner_counts, (("@js-owner", 1),))

    def test_per_owner_counts_are_sorted_and_multi_owner_files_count_each(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n"
        result = audit(content, ["b.py", "a.txt", "c.py", "a.py"])
        self.assertEqual(
            result.owner_counts, (("@alpha", 3), ("@beta", 3), ("@zeta", 1))
        )

    def test_coverage_percent_rounds_to_two_decimals(self) -> None:
        result = audit("* @x\n", ["a", "b", "c"])
        self.assertEqual(result.coverage_percent, 100.0)
        result = audit("/a @x\n", ["a", "b", "c"])
        self.assertEqual(result.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        result = audit("* @x\n", [])
        self.assertEqual(result.coverage_percent, 100.0)
        self.assertEqual(result.owner_counts, ())

    def test_duplicates_and_order_are_deterministic(self) -> None:
        paths = ["b.py", "a.py", "./a.py", "b.py"]
        first = audit("*.py @py\n", paths)
        second = audit("*.py @py\n", list(reversed(paths)))
        self.assertEqual(first.owned, ("a.py", "b.py"))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
