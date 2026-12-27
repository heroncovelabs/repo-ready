import unittest

from repo_ready.codeowners_audit_d27o10c_171 import (
    CodeownersRule,
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_token_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owner_counts, (("@js-owner", 1),))

    def test_inline_comment_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("/vendor/ # no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "/vendor/", ()),))

    def test_escaped_hash_pattern_is_a_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_clearing_rule_removes_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_rule_with_invalid_owner_is_skipped_in_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_matching_rule_returns_no_owners(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("apps/ @apps\n", "apps/x.py"), ("@apps",))
        self.assertEqual(owners_of("apps/ @apps\n", "nested/apps/x/y.py"), ("@apps",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/b.md"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        content = "build/logs @logs\n"
        self.assertEqual(owners_of(content, "build/logs/x.log"), ("@logs",))
        self.assertEqual(owners_of(content, "src/build/logs/x.log"), ())

    def test_unanchored_file_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("Makefile @build\n", "tools/Makefile"), ("@build",))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build"), ())

    def test_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())
        self.assertEqual(owners_of("/doc @d\n", "doc/a.md"), ("@d",))


class TestGlobs(unittest.TestCase):
    def test_star_does_not_cross_directories(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.js"), ("@js",))
        self.assertEqual(owners_of("*.js @js\n", "a/b/c.jsx"), ())

    def test_final_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/start.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/trouble.md"), ())

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        content = "/v?.txt @v\n"
        self.assertEqual(owners_of(content, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(content, "v10.txt"), ())

    def test_leading_double_star_matches_any_depth(self) -> None:
        content = "**/logs @logs\n"
        for path in ("logs/a", "build/logs/a", "deeply/nested/logs/x/y"):
            self.assertEqual(owners_of(content, path), ("@logs",), path)
        self.assertEqual(owners_of(content, "catalogs/a"), ())

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        content = "/src/** @src\n"
        self.assertEqual(owners_of(content, "src/a/b/c.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/src/c.py"), ())

    def test_middle_double_star_matches_zero_or_more_directories(self) -> None:
        content = "a/**/b.txt @b\n"
        self.assertEqual(owners_of(content, "a/b.txt"), ("@b",))
        self.assertEqual(owners_of(content, "a/x/y/b.txt"), ("@b",))

    def test_bare_double_star_matches_every_file(self) -> None:
        self.assertEqual(owners_of("** @all\n", "x/y/z.md"), ("@all",))


class TestDeadRulesAndIssues(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.md @docs\n* @default\n"
        audit = audit_codeowners(content, ["README.md", "notes.md"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (1, "shadowed"))
        self.assertIn("overridden by line(s) 2", issue.message)

    def test_partially_overridden_rule_is_not_shadowed(self) -> None:
        content = "*.md @docs\n/README.md @root\n"
        audit = audit_codeowners(content, ["README.md", "CHANGELOG.md"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_is_reported_and_not_applied(self) -> None:
        content = "* @default\n*.md @docs bad-owner\n"
        audit = audit_codeowners(content, ["README.md"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues],
            [(2, "invalid-owner")],
        )
        self.assertEqual(audit.owned, ("README.md",))
        self.assertEqual(audit.owner_counts, (("@default", 1),))

    def test_invalid_owner_handles_are_detected(self) -> None:
        for token in ("octocat", "@", "@-lead", "@org/", "@org/team/extra", "user@host"):
            self.assertFalse(is_valid_owner(token), token)
        for token in ("@octocat", "@org/team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handle_is_reported_with_its_text(self) -> None:
        audit = audit_codeowners("*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        self.assertEqual(audit.issues[0].kind, "invalid-owner")
        self.assertIn("bad, @org/", audit.issues[0].message)


class TestUnownedFiles(unittest.TestCase):
    def test_paths_without_matching_rule_are_unowned(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_clearing_rule_makes_path_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/x.c", "main.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("main.c",))

    def test_fully_owned_clean_audit_is_ok(self) -> None:
        audit = audit_codeowners("* @default\n", ["a", "b/c"])
        self.assertTrue(audit.ok)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("* @default\n", ["./a.py", "/a.py", "a.py", ""])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.total, 1)


class TestOwnerCountsAndCoverage(unittest.TestCase):
    CONTENT = "* @default\n*.js @js @shared\n/web/ @web\n/docs/ @docs\n"

    def test_effective_owners_for_any_file_list(self) -> None:
        mapping = effective_owners(parse_codeowners(self.CONTENT), ["b.md", "a.js", "web/x.js"])
        self.assertEqual(
            mapping,
            {
                "a.js": ("@js", "@shared"),
                "b.md": ("@default",),
                "web/x.js": ("@web",),
            },
        )

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        paths = ["z.md", "a.js", "web/x.js", "web/y.js", "b.md"]
        first = audit_codeowners(self.CONTENT, paths)
        second = audit_codeowners(self.CONTENT, list(reversed(paths)))
        self.assertEqual(first.owner_counts, second.owner_counts)
        self.assertEqual(
            first.owner_counts,
            (("@default", 2), ("@js", 1), ("@shared", 1), ("@web", 2)),
        )

    def test_owner_counts_are_sorted_by_owner(self) -> None:
        audit = audit_codeowners(self.CONTENT, ["a.js", "b.md"])
        owners = [owner for owner, _ in audit.owner_counts]
        self.assertEqual(owners, sorted(owners))

    def test_coverage_percentage_is_owned_share(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_percentage_is_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("/a @a\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_coverage_is_100_percent_with_no_tracked_paths(self) -> None:
        audit = audit_codeowners("* @default\n", [])
        self.assertEqual(audit.total, 0)
        self.assertEqual(audit.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
