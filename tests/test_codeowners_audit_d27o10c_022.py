import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d27o10c_022 import (
    Rule,
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsingComments(unittest.TestCase):
    """C1: comments, blank lines, and inline ``#`` handling."""

    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual(rules, (Rule(4, "*.py", ("@py-team",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_after_pattern_without_owners_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #This is an inline comment.\n")
        self.assertEqual(rules, (Rule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (Rule(1, "\\#notes", ("@me",)),))


class TestPrecedenceOrder(unittest.TestCase):
    """C4: last matching rule wins."""

    def test_later_rule_overrides_earlier_rule(self) -> None:
        content = "* @everyone\n*.py @py-team\n"
        self.assertEqual(owners_of(content, "app/main.py"), ("@py-team",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_reordering_changes_the_winner(self) -> None:
        content = "*.py @py-team\n* @everyone\n"
        self.assertEqual(owners_of(content, "app/main.py"), ("@everyone",))

    def test_later_directory_rule_overrides_earlier_glob(self) -> None:
        content = "*.md @docs-glob\n/docs/ @docs-team\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs-team",))
        self.assertEqual(owners_of(content, "other/guide.md"), ("@docs-glob",))

    def test_invalid_later_rule_is_skipped_so_earlier_rule_applies(self) -> None:
        content = "*.py @py-team\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@py-team",))


class TestAnchoring(unittest.TestCase):
    """C4: anchored vs unanchored patterns."""

    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "build @build-team\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@build-team",))
        self.assertEqual(owners_of(content, "src/build/out.txt"), ("@build-team",))

    def test_leading_slash_anchors_to_repository_root(self) -> None:
        content = "/build @build-team\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@build-team",))
        self.assertEqual(owners_of(content, "src/build/out.txt"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @api-team\n"
        self.assertEqual(owners_of(content, "docs/api/v1.md"), ("@api-team",))
        self.assertEqual(owners_of(content, "vendor/docs/api/v1.md"), ())

    def test_trailing_slash_matches_directory_at_any_depth(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs/a.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "srv/logs/a.txt"), ("@ops",))

    def test_trailing_slash_does_not_match_a_file_of_that_name(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs"), ())

    def test_star_in_directory_pattern_matches_direct_children_only(self) -> None:
        content = "/docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/deep.md"), ())

    def test_double_star_prefix_matches_any_depth(self) -> None:
        content = "**/secrets.yml @sec\n"
        self.assertEqual(owners_of(content, "secrets.yml"), ("@sec",))
        self.assertEqual(owners_of(content, "a/b/secrets.yml"), ("@sec",))

    def test_star_and_question_do_not_cross_slashes(self) -> None:
        content = "src/*.py @py\nsrc/?.c @c\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/x/a.py"), ())
        self.assertEqual(owners_of(content, "src/a.c"), ("@c",))
        self.assertEqual(owners_of(content, "src/ab.c"), ())


class TestDeadRules(unittest.TestCase):
    """C2/C4: shadowed dead rules are reported, live ones are not."""

    def test_fully_shadowed_rule_is_reported(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
        shadowed = [issue for issue in audit.issues if issue.kind == "shadowed"]
        self.assertEqual([issue.line for issue in shadowed], [1])

    def test_partly_shadowed_rule_is_not_reported(self) -> None:
        # ``/docs/`` loses docs/a.md to ``*.md`` but still wins docs/b.txt, so it is live.
        content = "* @everyone\n/docs/ @docs\n*.md @md\n"
        audit = audit_codeowners(content, ["docs/a.md", "docs/b.txt"])
        self.assertEqual([i.line for i in audit.issues if i.kind == "shadowed"], [1])

    def test_rule_matching_no_tracked_file_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_shadowed_rule_with_invalid_owner_is_reported_only_as_invalid(self) -> None:
        content = "*.py @a bad-owner\n*.py @b\n"
        audit = audit_codeowners(content, ["x.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnownedFiles(unittest.TestCase):
    """C4/C2: unowned files, empty-owner rules, and no-match fallbacks."""

    def test_file_without_matching_rule_is_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(audit.owned_paths, ("a.py",))
        self.assertEqual(audit.unowned_paths, ("b.txt",))

    def test_rule_without_owners_makes_matching_files_unowned(self) -> None:
        content = "* @everyone\n/vendor/\n"
        audit = audit_codeowners(content, ["vendor/lib.c", "src/a.c"])
        self.assertEqual(audit.unowned_paths, ("vendor/lib.c",))
        self.assertEqual(audit.owned_paths, ("src/a.c",))

    def test_invalid_owner_rule_does_not_leave_files_unowned_when_earlier_rule_applies(
        self,
    ) -> None:
        audit = audit_codeowners("* @everyone\n*.py nobody\n", ["a.py"])
        self.assertEqual(audit.owned_paths, ("a.py",))
        self.assertEqual(audit.unowned_paths, ())

    def test_invalid_owner_is_reported_with_its_line(self) -> None:
        audit = audit_codeowners("# hdr\n\n*.py @ok nobody\n", ["a.py"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertEqual(audit.issues[0].line, 3)
        self.assertIn("nobody", audit.issues[0].message)

    def test_inline_comment_words_are_not_reported_as_invalid_owners(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned_paths, ("a.js",))

    def test_owner_handle_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["./a.py", "a.py", "dir\\b.py"])
        self.assertEqual(audit.owned_paths, ("a.py", "dir/b.py"))
        self.assertEqual(normalize_path("./x//y/"), "x/y")

    def test_paths_escaping_repository_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @x\n", ["../outside.py"])
        with self.assertRaises(ValueError):
            audit_codeowners("* @x\n", ["/abs/path.py"])


class TestOwnerCountsAndCoverage(unittest.TestCase):
    """C3: deterministic per-owner counts and coverage percentage."""

    CONTENT = "* @everyone\n*.py @py-team\n/docs/ @docs-team @py-team\n"
    FILES = ["app.py", "lib/util.py", "docs/a.md", "README.md", "notes.txt"]

    def test_per_owner_counts_are_sorted_and_count_multi_owner_files_for_each(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(
            list(audit.owner_file_counts.items()),
            [("@docs-team", 1), ("@everyone", 2), ("@py-team", 3)],
        )

    def test_counts_are_independent_of_input_order(self) -> None:
        forward = audit_codeowners(self.CONTENT, self.FILES)
        backward = audit_codeowners(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(forward.owner_file_counts, backward.owner_file_counts)
        self.assertEqual(forward.owned_paths, backward.owned_paths)
        self.assertEqual(forward.issues, backward.issues)

    def test_coverage_fraction_and_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.txt", "d.md"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage, Fraction(1, 2))
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_percentage_is_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage, Fraction(1))
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, {})
        self.assertTrue(audit.ok)


if __name__ == "__main__":
    unittest.main()
