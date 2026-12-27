import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o10c_095 import (
    Rule,
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    pattern_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


def kinds(report) -> list[tuple[int, str]]:
    return [(issue.line, issue.kind) for issue in report.issues]


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_is_skipped(self) -> None:
        rules = parse_codeowners("# just a comment\n*.py @py\n")
        self.assertEqual(rules, (Rule(2, "*.py", ("@py",)),))

    def test_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("\n   \n*.py @py\n\n")
        self.assertEqual(rules, (Rule(3, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_directly_after_pattern_leaves_no_owner(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))
        self.assertEqual(owners_of("*.js #no owner here\n", "a.js"), ())

    def test_comment_text_is_never_reported_as_invalid_owner(self) -> None:
        report = audit_codeowners("*.js @js-owner #not-an-owner!!\n", ["a.js"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.owned, ("a.js",))

    def test_escaped_hash_pattern_is_a_pattern_not_a_comment(self) -> None:
        self.assertEqual(parse_codeowners("\\#notes @me\n"), (Rule(1, "\\#notes", ("@me",)),))
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_hash_inside_token_is_literal(self) -> None:
        self.assertEqual(parse_codeowners("a#b @me\n"), (Rule(1, "a#b", ("@me",)),))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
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

    def test_line_with_invalid_owner_is_ignored_for_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_with_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/guide.md", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/guide.md", "x/docs/guide.md"))
        self.assertTrue(pattern_matches("/build", "build/out.o"))
        self.assertFalse(pattern_matches("/build", "src/build/out.o"))

    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.log", "a/b/c/debug.log"))
        self.assertTrue(pattern_matches("Makefile", "src/Makefile"))
        self.assertFalse(pattern_matches("*.log", "a/b/debug.txt"))

    def test_anchored_directory_rule_only_at_root(self) -> None:
        content = "/docs/ @root-docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@root-docs",))
        self.assertEqual(owners_of(content, "pkg/docs/a.md"), ())

    def test_unanchored_directory_rule_at_any_depth(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/docs/a.md"), ("@docs",))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertEqual(owners_of("/lib @lib\n", "lib/x/y/z.c"), ("@lib",))

    def test_file_pattern_does_not_match_sibling_with_same_prefix(self) -> None:
        self.assertEqual(owners_of("/lib @lib\n", "library/x.c"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/out.o"))
        self.assertFalse(pattern_matches("build/", "build"))

    def test_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs"))
        self.assertTrue(pattern_matches("a/**/z.c", "a/z.c"))
        self.assertTrue(pattern_matches("a/**/z.c", "a/b/c/z.c"))
        self.assertTrue(pattern_matches("abc/**", "abc/x/y"))
        self.assertFalse(pattern_matches("abc/**", "abc"))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertTrue(pattern_matches("file?.txt", "d/file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported_dead(self) -> None:
        content = "*.js @a\n*.js @b\n"
        report = audit_codeowners(content, ["app.js", "lib/x.js"])
        self.assertEqual(kinds(report), [(1, "dead")])
        self.assertIn("shadowed by line(s) 2", report.issues[0].message)

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        content = "* @a\n/web/ @b\n"
        report = audit_codeowners(content, ["web/x.js", "README.md"])
        self.assertEqual(report.issues, ())

    def test_rule_matching_no_files_is_dead(self) -> None:
        report = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(kinds(report), [(1, "dead")])
        self.assertIn("matches no file", report.issues[0].message)

    def test_rule_winning_for_one_file_is_alive(self) -> None:
        report = audit_codeowners("* @a\n*.py @py\n", ["x.py", "README"])
        self.assertEqual(report.issues, ())

    def test_rule_with_no_owners_that_wins_is_not_dead(self) -> None:
        report = audit_codeowners("* @a\n/vendor/\n", ["vendor/x.c", "src/m.c"])
        self.assertEqual(report.issues, ())
        self.assertEqual(report.unowned, ("vendor/x.c",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @src\n"
        report = audit_codeowners(content, ["src/a.py", "README.md", "docs/b.md"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("README.md", "docs/b.md"))
        self.assertFalse(report.ok)

    def test_invalid_owner_handle_is_reported_with_line(self) -> None:
        content = "* @ok\n*.md @bad_name\n*.py user@@x\n*.c @org/team\n"
        report = audit_codeowners(content, ["a.md", "b.py", "c.c"])
        invalid = [i for i in report.issues if i.kind == "invalid-owner"]
        self.assertEqual([i.line for i in invalid], [2, 3])
        self.assertIn("@bad_name", invalid[0].message)

    def test_invalid_handle_rule_does_not_own_files(self) -> None:
        report = audit_codeowners("* @ok\n*.md @bad_name\n", ["a.md"])
        self.assertEqual(report.owned, ("a.md",))
        self.assertEqual(report.owner_counts, {"@ok": 1})

    def test_owner_validity_rules(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@my-org/team.name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@bad_name"))
        self.assertFalse(is_valid_owner("@-lead"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))
        self.assertFalse(is_valid_owner("plainword"))

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        report = audit_codeowners("* @a\n", ["./x/y.c", "x\\y.c", "x/y.c"])
        self.assertEqual(report.owned, ("x/y.c",))

    def test_path_escaping_repository_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("../outside.c")
        with self.assertRaises(ValueError):
            normalize_path("/abs/path.c")

    def test_clean_audit_is_ok(self) -> None:
        report = audit_codeowners("* @a\n", ["x.c"])
        self.assertTrue(report.ok)


class TestCounts(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n/src/ @team/core @amy\n*.md @amy\n"
        files = ["src/a.py", "src/b.py", "docs/x.md", "README.md", "src/c.md", "LICENSE"]
        report = audit_codeowners(content, files)
        self.assertEqual(list(report.owner_counts), ["@amy", "@team/core", "@zed"])
        self.assertEqual(report.owner_counts, {"@amy": 5, "@team/core": 2, "@zed": 1})

    def test_counts_are_independent_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_codeowners(content, ["x.py", "y.txt", "z/w.py"])
        second = audit_codeowners(content, ["z/w.py", "y.txt", "x.py"])
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owned, second.owned)

    def test_coverage_fraction_and_percent(self) -> None:
        report = audit_codeowners("/src/ @src\n", ["src/a.py", "src/b.py", "x.md", "y.md"])
        self.assertEqual(report.total, 4)
        self.assertEqual(report.coverage, Fraction(1, 2))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        report = audit_codeowners("/a/ @a\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_coverage_of_empty_file_list_is_full(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.coverage, Fraction(1))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
