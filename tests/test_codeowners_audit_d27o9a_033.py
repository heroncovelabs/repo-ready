import unittest

from repo_ready.codeowners_audit_d27o9a_033 import (
    audit_repository,
    coverage_percent,
    match_pattern,
    owner_file_counts,
    parse_rules,
    resolve_owners,
)


class TestParsing(unittest.TestCase):
    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_rules("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_rule_with_only_inline_comment_has_no_owner(self) -> None:
        rules = parse_rules("*.css #no owner here @someone\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].owners, ())

    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_rules("# header\n\n   \n*.py @py\n")
        self.assertEqual([r.line for r in rules], [4])

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_rules("\\#notes @me\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertEqual(rules[0].owners, ("@me",))


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.py", "a/b/c.py"))
        self.assertTrue(match_pattern("docs", "x/docs/readme.md"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/readme.md"))
        self.assertFalse(match_pattern("/docs/", "x/docs/readme.md"))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_double_star_crosses_directories(self) -> None:
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_rules("* @global\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "a.md"), ("@global",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        rules = parse_rules("/src/ @src\n/src/*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/a.md"), ("@src",))

    def test_rule_without_owners_clears_earlier_ownership(self) -> None:
        rules = parse_rules("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/x.c"), ())


class TestAnchoringResolution(unittest.TestCase):
    def test_anchored_rule_does_not_own_nested_same_name(self) -> None:
        rules = parse_rules("/build/ @ops\n")
        self.assertEqual(resolve_owners(rules, "build/out.bin"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "pkg/build/out.bin"), ())

    def test_unanchored_directory_owns_nested_same_name(self) -> None:
        rules = parse_rules("build/ @ops\n")
        self.assertEqual(resolve_owners(rules, "pkg/build/out.bin"), ("@ops",))


class TestDeadRulesAndInvalidOwners(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported_dead(self) -> None:
        report = audit_repository("*.py @old\n*.py @new\n", ["a.py", "b/c.py"])
        self.assertEqual(report.dead_rules, (1,))

    def test_partially_used_rule_is_not_dead(self) -> None:
        report = audit_repository("*.py @py\n/a.py @a\n", ["a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handle_is_reported_and_rule_skipped(self) -> None:
        report = audit_repository("*.go @not_valid!\n*.go @go-team\n", ["m.go"])
        self.assertEqual(report.invalid_owners, ((1, "@not_valid!"),))
        self.assertEqual(resolve_owners(report.rules, "m.go"), ("@go-team",))

    def test_invalid_only_rule_does_not_grant_ownership(self) -> None:
        report = audit_repository("*.go @bad@@\n", ["m.go"])
        self.assertEqual(report.unowned, ("m.go",))
        self.assertEqual(report.coverage, 0.0)


class TestUnownedFiles(unittest.TestCase):
    def test_paths_without_matching_rule_are_unowned(self) -> None:
        report = audit_repository("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("README.md",))

    def test_duplicate_tracked_paths_are_counted_once(self) -> None:
        report = audit_repository("* @all\n", ["a", "a", "b"])
        self.assertEqual(report.owned, ("a", "b"))


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy\n"
        paths = ["b.md", "a.py", "c.py"]
        counts = owner_file_counts(content, paths)
        self.assertEqual(counts, {"@amy": 2, "@zed": 1})
        self.assertEqual(list(counts), ["@amy", "@zed"])
        self.assertEqual(owner_file_counts(content, reversed(paths)), counts)

    def test_multi_owner_file_counts_for_each_owner(self) -> None:
        counts = owner_file_counts("*.py @a @b\n", ["x.py"])
        self.assertEqual(counts, {"@a": 1, "@b": 1})

    def test_unowned_files_are_not_counted_for_any_owner(self) -> None:
        counts = owner_file_counts("*.py @a\n", ["x.py", "y.md"])
        self.assertEqual(counts, {"@a": 1})

    def test_coverage_percentage_is_rounded_to_two_decimals(self) -> None:
        report = audit_repository("*.py @a\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.coverage, 33.33)

    def test_full_coverage_is_one_hundred(self) -> None:
        self.assertEqual(audit_repository("* @a\n", ["a"]).coverage, 100.0)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        self.assertEqual(coverage_percent(0, 0), 100.0)


if __name__ == "__main__":
    unittest.main()
