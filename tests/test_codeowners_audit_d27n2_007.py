import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27n2_007 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_skips_comment_and_blank_lines(self) -> None:
        rules = parse_codeowners("# leading comment\n\n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py-team",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_produces_no_invalid_owner_issue(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_inline_comment_after_pattern_only_leaves_no_owners(self) -> None:
        rules = parse_codeowners("/vendor/ #no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "/vendor/", ()),))

    def test_escaped_hash_pattern_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (CodeownersRule(1, "\\#notes", ("@me",)),))
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_rule_keeps_its_original_line_number(self) -> None:
        rules = parse_codeowners("\n# c\n\n/docs/ @docs\n")
        self.assertEqual(rules[0].line, 4)

    def test_path_normalization_rejects_escapes_and_absolute_paths(self) -> None:
        self.assertEqual(normalize_path("./src\\a.py"), "src/a.py")
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")
        with self.assertRaises(ValueError):
            normalize_path("../outside.py")


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_line_with_invalid_owner_is_skipped_during_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "a/b/c.py"), ("@py",))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        content = "docs/guide @g\n"
        self.assertEqual(owners_of(content, "docs/guide"), ("@g",))
        self.assertEqual(owners_of(content, "x/docs/guide"), ())

    def test_leading_slash_anchors_pattern(self) -> None:
        self.assertEqual(owners_of("/build.sh @ops\n", "build.sh"), ("@ops",))
        self.assertEqual(owners_of("/build.sh @ops\n", "tools/build.sh"), ())

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("docs/ @d\n", "a/docs/x.md"), ("@d",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/docs/ @d\n", "a/docs/x.md"), ())
        self.assertEqual(owners_of("/docs/ @d\n", "docs/x.md"), ("@d",))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("/docs/ @d\n", "docs"), ())

    def test_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/src @s\n", "srcs/a.py"), ())

    def test_question_mark_and_double_star(self) -> None:
        self.assertEqual(owners_of("file?.txt @q\n", "file1.txt"), ("@q",))
        self.assertEqual(owners_of("file?.txt @q\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs/** @l\n", "a/b/logs/x/y.log"), ("@l",))


class TestOwnerValidity(unittest.TestCase):
    def test_valid_owners(self) -> None:
        for token in ("@octocat", "@a-b1", "@org/team-name", "dev+ci@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owners(self) -> None:
        for token in ("octocat", "@", "@-lead", "@dou--ble", "@org/", "user@host"):
            self.assertFalse(is_valid_owner(token), token)

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertIn("bad", audit.issues[0].message)

    def test_invalid_rule_does_not_grant_coverage(self) -> None:
        audit = audit_codeowners("*.md bad-owner\n", ["a.md"])
        self.assertEqual(audit.unowned, ("a.md",))
        self.assertEqual(audit.owner_counts, ())


class TestShadowedDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_dead(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)
        self.assertEqual([rule.line for rule in audit.dead_rules], [1])

    def test_rule_winning_for_some_path_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.dead_rules, ())

    def test_duplicate_pattern_shadows_earlier_line(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", ["a/f"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n* @all\n", ["a.py"])
        self.assertEqual(audit.issues, ())


class TestUnownedAndCounts(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["src/a.py", "README.md", "vendor/x.c"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md", "vendor/x.c"))
        self.assertFalse(audit.ok)

    def test_cleared_rule_leaves_file_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/a.c", "b.c"])
        self.assertEqual(audit.unowned, ("vendor/a.c",))
        self.assertEqual(audit.owned, ("b.c",))

    def test_duplicates_and_order_are_normalized(self) -> None:
        audit = audit_codeowners("* @d\n", ["b.txt", "./a.txt", "b.txt"])
        self.assertEqual(audit.owned, ("a.txt", "b.txt"))

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n/src/ @alice @bob\n/src/web/ @alice\n"
        paths = ["src/web/app.js", "src/main.py", "docs/a.md", "src/main.py"]
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(first.owner_counts, (("@alice", 2), ("@bob", 1), ("@zed", 1)))
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(first.owned, second.owned)

    def test_multi_owner_file_counts_once_per_owner(self) -> None:
        audit = audit_codeowners("*.py @a @b\n", ["x.py"])
        self.assertEqual(audit.owner_counts, (("@a", 1), ("@b", 1)))

    def test_exact_coverage_fraction_and_percent(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["a.py", "b.py", "vendor/c.py", "R.md"])
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_thirds_are_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md"])
        self.assertEqual(audit.coverage, Fraction(2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertTrue(audit.ok)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
