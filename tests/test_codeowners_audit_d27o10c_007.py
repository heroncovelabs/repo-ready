import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o10c_007 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_and_blank_comments_are_skipped(self) -> None:
        rules = parse_codeowners("# leading\n\n   # indented\n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_hash_ends_owner_list(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))

    def test_inline_hash_directly_after_pattern_yields_no_owner(self) -> None:
        rules = parse_codeowners("*.js #This is an inline comment @js-owner\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(owners_of("*.js #note @js-owner\n", "a.js"), ())

    def test_inline_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_later_rule_overrides_earlier_even_if_less_specific(self) -> None:
        content = "/src/app.py @specific\n* @catch-all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@catch-all",))

    def test_no_matching_rule_means_no_owners(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "main.py"), ())

    def test_rule_without_owners_clears_earlier_owners(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "docs @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/docs/a.md"), ("@docs",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/docs/a.md"), ())

    def test_middle_slash_anchors_to_root(self) -> None:
        content = "apps/web @web\n"
        self.assertEqual(owners_of(content, "apps/web/index.js"), ("@web",))
        self.assertEqual(owners_of(content, "x/apps/web/index.js"), ())

    def test_unanchored_glob_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.log @ops\n", "a/b/c.log"), ("@ops",))

    def test_anchored_glob_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/*.log @ops\n", "a/c.log"), ())
        self.assertEqual(owners_of("/*.log @ops\n", "c.log"), ("@ops",))

    def test_directory_only_pattern_covers_contents_not_files(self) -> None:
        content = "build/ @ops\n"
        self.assertEqual(owners_of(content, "build/out/x.o"), ("@ops",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("a/**/z.py @z\n", "a/b/c/z.py"), ("@z",))
        self.assertEqual(owners_of("a/** @z\n", "a/b/c.py"), ("@z",))

    def test_question_mark_matches_single_non_slash_char(self) -> None:
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file12.txt"), ())


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.js @a\napp.js @b\n"
        audit = audit_codeowners(content, ["app.js"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_partially_overridden_rule_is_not_shadowed(self) -> None:
        content = "*.js @a\napp.js @b\n"
        audit = audit_codeowners(content, ["app.js", "lib.js"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_never_shadows_or_wins(self) -> None:
        content = "*.py @good\n*.py @not-valid!\n"
        audit = audit_codeowners(content, ["a.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.owner_counts, (("@good", 1),))


class TestUnownedFiles(unittest.TestCase):
    def test_paths_without_rule_are_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "README.md"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_path_won_by_ownerless_rule_is_unowned(self) -> None:
        audit = audit_codeowners("* @team\n/vendor/\n", ["vendor/x.c", "src/y.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("src/y.c",))

    def test_fully_covered_repository_is_ok(self) -> None:
        audit = audit_codeowners("* @team\n", ["a", "b/c"])
        self.assertEqual(audit.unowned, ())
        self.assertTrue(audit.ok)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("* @team\n", ["./a.txt", "a.txt", "b\\c.txt"])
        self.assertEqual(audit.owned, ("a.txt", "b/c.txt"))

    def test_absolute_and_escaping_paths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @team\n", ["/etc/passwd"])
        with self.assertRaises(ValueError):
            normalize_path("../outside.txt")


class TestInvalidOwners(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        for token in ["@octocat", "@org/team-name", "dev@example.com"]:
            self.assertTrue(is_valid_owner(token), token)

    def test_rejects_malformed_handles(self) -> None:
        for token in ["octocat", "@-bad", "@bad-", "@org/", "@a" * 30, "user@", "@"]:
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owner_with_line(self) -> None:
        audit = audit_codeowners("# header\n*.py bad-owner\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertIn("bad-owner", audit.issues[0].message)


class TestOwnerCountsAndCoverage(unittest.TestCase):
    CONTENT = "* @default\n*.js @js @default\n/docs/ @docs\n/vendor/\n"
    PATHS = ["app.js", "lib/x.py", "docs/a.md", "vendor/v.c", "z.js", "z.js"]

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.owner_counts,
            (("@default", 3), ("@docs", 1), ("@js", 2)),
        )
        again = audit_codeowners(self.CONTENT, reversed(self.PATHS))
        self.assertEqual(audit.owner_counts, again.owner_counts)
        self.assertEqual(audit.owned, again.owned)

    def test_coverage_is_exact_fraction_and_percent(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.PATHS)
        self.assertEqual(audit.total, 5)
        self.assertEqual(audit.coverage, Fraction(4, 5))
        self.assertEqual(audit.coverage_percent, 80.0)

    def test_empty_repository_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @team\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
