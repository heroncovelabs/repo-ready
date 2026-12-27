import unittest

from repo_ready.codeowners_audit_d27o10c_147 import (
    audit_codeowners,
    is_valid_owner,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([r.line for r in rules], [4])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_after_pattern_yields_no_owners(self) -> None:
        rules = parse_codeowners("/docs/ #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_a_literal_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @docs\n", "#notes"), ("@docs",))

    def test_hash_inside_owner_token_is_invalid_not_comment(self) -> None:
        rules = parse_codeowners("*.md @a#b\n")
        self.assertEqual(rules[0].invalid_owners, ("@a#b",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @global\n*.py @py\n"
        self.assertEqual(owners_of(content, "tool.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@global",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "*.py @py\n* @global\n"
        self.assertEqual(owners_of(content, "tool.py"), ("@global",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        content = "* @global\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/app.c"), ("@global",))

    def test_rule_with_invalid_owner_is_skipped_when_resolving(self) -> None:
        content = "* @global\n*.py @not!valid\n"
        self.assertEqual(owners_of(content, "tool.py"), ("@global",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build.log @ops\n", "a/b/build.log"), ("@ops",))

    def test_unanchored_directory_matches_anywhere(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "pkg/docs/index.md"), ("@docs",))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("/build.log @ops\n", "a/build.log"), ())
        self.assertEqual(owners_of("/build.log @ops\n", "build.log"), ("@ops",))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertEqual(owners_of("docs/api @x\n", "pkg/docs/api/a.md"), ())
        self.assertEqual(owners_of("docs/api @x\n", "docs/api/a.md"), ("@x",))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/src/ @core\n", "src/a.py"), ("@core",))
        self.assertEqual(owners_of("/src/ @core\n", "x/src/a.py"), ())

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "docs"), ())

    def test_directory_prefix_must_end_on_segment_boundary(self) -> None:
        self.assertEqual(owners_of("/doc @d\n", "docs/a.md"), ())

    def test_star_segment_reaches_direct_children_only(self) -> None:
        content = "/docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/deep/a.md"), ())

    def test_star_and_question_do_not_cross_slashes(self) -> None:
        self.assertEqual(owners_of("/a?c @x\n", "abc"), ("@x",))
        self.assertEqual(owners_of("/a?c @x\n", "a/c"), ())
        self.assertEqual(owners_of("/a*c @x\n", "a/b/c"), ())

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs/ @ops\n", "a/b/logs/x.txt"), ("@ops",))
        self.assertEqual(owners_of("/apps/**/x.js @ui\n", "apps/a/b/x.js"), ("@ui",))
        self.assertEqual(owners_of("/apps/** @ui\n", "apps/a/b/x.js"), ("@ui",))


class TestDeadRulesAndIssues(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_reported_shadowed(self) -> None:
        audit = audit_codeowners("*.py @a\n*.py @b\n", ["x.py", "pkg/y.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_rule_winning_some_path_is_not_shadowed(self) -> None:
        audit = audit_codeowners("*.py @a\n/x.py @b\n", ["x.py", "y.py"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_reported_unmatched(self) -> None:
        audit = audit_codeowners("/gone/ @a\n", ["src/x.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("*.py @ok\n*.md @-bad\n", ["a.md", "b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])

    def test_invalid_rule_does_not_shadow_or_own(self) -> None:
        audit = audit_codeowners("* @global\n*.py @bad!\n", ["a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.owner_counts, {"@global": 1})
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])

    def test_valid_owner_handles(self) -> None:
        for token in ["@user", "@org/team", "dev@example.com", "@a-b", "@a/b.c_d"]:
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owner_handles(self) -> None:
        for token in ["user", "@", "@-user", "@user-", "@a--b", "@org/", "@a/", "x@", "@" + "a" * 40]:
            self.assertFalse(is_valid_owner(token), token)


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("/src/ @core\n", ["src/a.py", "README.md", "src/a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_owner_without_owners_rule_leaves_file_unowned(self) -> None:
        audit = audit_codeowners("* @all\n/vendor/ \n", ["vendor/x.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))

    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta\n*.py @beta @alpha\n/docs/ @alpha\n"
        paths = ["b.py", "a.py", "docs/x.md", "c.txt", "docs/y.py"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(audit.owner_counts, {"@alpha": 4, "@beta": 2, "@zeta": 1})
        self.assertEqual(list(audit.owner_counts), ["@alpha", "@beta", "@zeta"])
        again = audit_codeowners(content, reversed(paths))
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_coverage_percent(self) -> None:
        audit = audit_codeowners("*.py @a\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_percent_is_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @a\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        audit = audit_codeowners("*.py @a\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())

    def test_fully_owned_clean_file_is_ok(self) -> None:
        self.assertTrue(audit_codeowners("* @a\n", ["x", "y/z"]).ok)

    def test_paths_outside_repository_are_rejected(self) -> None:
        for bad in ["../x", "/abs/x", "", "  "]:
            with self.assertRaises(ValueError, msg=bad):
                normalize_path(bad)
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../escape"])

    def test_backslash_paths_are_normalized(self) -> None:
        self.assertEqual(normalize_path("src\\a.py"), "src/a.py")


if __name__ == "__main__":
    unittest.main()
