import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d25o5_197 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    matches_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_pattern_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(owners_of("*.js #no owner here\n", "a.js"), ())

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (CodeownersRule(1, "\\#notes", ("@me",)),))
        self.assertTrue(matches_pattern("\\#notes", "#notes"))

    def test_escaped_hash_pattern_is_not_matched_by_comment_text(self) -> None:
        self.assertFalse(matches_pattern("\\#notes", "notes"))


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(matches_pattern("README.md", "README.md"))
        self.assertTrue(matches_pattern("README.md", "docs/sub/README.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(matches_pattern("/build", "build"))
        self.assertFalse(matches_pattern("/build", "src/build/out.txt"))
        self.assertFalse(matches_pattern("docs/api", "x/docs/api"))
        self.assertTrue(matches_pattern("docs/api", "docs/api/v1.md"))

    def test_slash_in_middle_anchors_pattern(self) -> None:
        self.assertTrue(matches_pattern("apps/web", "apps/web/index.ts"))
        self.assertFalse(matches_pattern("apps/web", "x/apps/web/index.ts"))

    def test_directory_pattern_owns_contents_but_not_same_named_file(self) -> None:
        self.assertTrue(matches_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(matches_pattern("docs/", "docs"))

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertTrue(matches_pattern("/docs/*", "docs/a.md"))
        self.assertFalse(matches_pattern("/docs/*", "docs/a/b.md"))
        self.assertTrue(matches_pattern("*.js", "src/deep/x.js"))
        self.assertFalse(matches_pattern("/src/*.js", "src/deep/x.js"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(matches_pattern("file?.txt", "a/file1.txt"))
        self.assertFalse(matches_pattern("file?.txt", "a/file12.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(matches_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(matches_pattern("/src/**", "src/a/b/c.py"))
        self.assertTrue(matches_pattern("/src/**/test.py", "src/test.py"))
        self.assertTrue(matches_pattern("/src/**/test.py", "src/x/y/test.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @global\n*.py @py\n/src/core.py @core\n"
        self.assertEqual(owners_of(content, "src/core.py"), ("@core",))
        self.assertEqual(owners_of(content, "src/other.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@global",))

    def test_order_matters_not_specificity(self) -> None:
        self.assertEqual(owners_of("/a.txt @first\n* @second\n", "a.txt"), ("@second",))
        self.assertEqual(owners_of("* @second\n/a.txt @first\n", "a.txt"), ("@first",))

    def test_rule_with_no_owners_unowns_path_and_overrides_earlier_rules(self) -> None:
        self.assertEqual(owners_of("* @all\nvendor/\n", "vendor/x.js"), ())

    def test_invalid_owner_rule_is_ignored_during_resolution(self) -> None:
        content = "* @all\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@all",))

    def test_unmatched_path_has_no_owners(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "src/app.py"), ())

    def test_normalize_path_rejects_escapes_and_absolute(self) -> None:
        self.assertEqual(normalize_path("./a\\b.txt"), "a/b.txt")
        with self.assertRaises(ValueError):
            normalize_path("../secret")
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ["@user", "@org/team-name", "dev@example.com"]:
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ["user", "@-bad", "@bad-", "@org/", "@a/b/c", "x@", "@"]:
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_line(self) -> None:
        audit = audit_codeowners("*.py not-valid @ok\n", ["a.py"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertEqual(kinds, [(1, "invalid-owner")])
        self.assertFalse(audit.ok)


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_dead(self) -> None:
        audit = audit_codeowners("*.py @early\n*.py @late\n", ["a.py", "b/c.py"])
        dead = [i for i in audit.issues if i.kind == "dead"]
        self.assertEqual([i.line for i in dead], [1])
        self.assertIn("overridden by line(s) 2", dead[0].message)

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("*.py @early\n/a.py @late\n", ["a.py", "b.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "dead"], [])

    def test_rule_matching_no_tracked_path_is_dead(self) -> None:
        audit = audit_codeowners("/gone/ @nobody\n", ["src/a.py"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues], [(1, "dead")]
        )
        self.assertIn("matches no tracked path", audit.issues[0].message)

    def test_rule_with_invalid_owner_is_not_reported_as_dead(self) -> None:
        audit = audit_codeowners("*.py bad owner-token\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed_sorted_and_deduplicated(self) -> None:
        content = "*.py @py\n"
        audit = audit_codeowners(content, ["z.md", "a.py", "a.py", "m/b.txt"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("m/b.txt", "z.md"))
        self.assertFalse(audit.ok)

    def test_empty_repository_is_fully_covered(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_per_owner_counts_are_deterministic(self) -> None:
        content = "* @zeta\n/src/ @alpha @beta\n/src/x.py @alpha\n"
        audit = audit_codeowners(content, ["src/x.py", "src/y.py", "README.md"])
        self.assertEqual(
            audit.owner_counts, (("@alpha", 2), ("@beta", 1), ("@zeta", 1))
        )
        again = audit_codeowners(content, ["README.md", "src/y.py", "src/x.py"])
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_rule_without_owners_does_not_count_toward_coverage(self) -> None:
        audit = audit_codeowners("* @all\n*.md\n", ["a.md", "b.py"])
        self.assertEqual(audit.unowned, ("a.md",))
        self.assertEqual(audit.owner_counts, (("@all", 1),))


if __name__ == "__main__":
    unittest.main()
