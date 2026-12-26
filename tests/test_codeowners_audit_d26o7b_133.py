import unittest

from repo_ready.codeowners_audit_d26o7b_133 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_hash_after_owner_is_a_comment(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))

    def test_inline_hash_is_not_an_owner_valid_or_invalid(self) -> None:
        rules = parse_codeowners("*.js @js-owner #@hidden not-valid!\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_hash_directly_after_pattern_leaves_no_owners(self) -> None:
        rules = parse_codeowners("*.js #comment @hidden\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))

    def test_escaped_hash_pattern_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (CodeownersRule(1, "\\#notes", ("@me",)),))
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_wins_when_later_does_not_match(self) -> None:
        content = "* @default\n*.js @js\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_later_general_rule_overrides_earlier_specific_rule(self) -> None:
        content = "/src/a.py @specific\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@everyone",))

    def test_matching_rule_without_owners_makes_path_unowned(self) -> None:
        content = "* @default\n/vendor/ \n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_rule_with_invalid_owner_is_not_applied(self) -> None:
        content = "* @default\n*.py @bad-\n"
        self.assertEqual(owners_of(content, "a.py"), ("@default",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "a.js"))
        self.assertTrue(pattern_matches("*.js", "x/y/z.js"))

    def test_pattern_with_leading_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build.sh", "build.sh"))
        self.assertFalse(pattern_matches("/build.sh", "tools/build.sh"))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/guide.md", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/guide.md", "a/docs/guide.md"))

    def test_unanchored_directory_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("logs/", "app/logs/today.txt"))
        self.assertFalse(pattern_matches("/logs/", "app/logs/today.txt"))

    def test_star_segment_owns_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/intro.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/build/troubleshooting.md"))

    def test_double_star_spans_any_depth(self) -> None:
        self.assertTrue(pattern_matches("a/**/b.txt", "a/b.txt"))
        self.assertTrue(pattern_matches("a/**/b.txt", "a/x/y/b.txt"))
        self.assertTrue(pattern_matches("apps/**", "apps/x/y.py"))

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertTrue(pattern_matches("/a?.txt", "ab.txt"))
        self.assertFalse(pattern_matches("/a?.txt", "a/b.txt"))
        self.assertFalse(pattern_matches("/*.txt", "dir/x.txt"))

    def test_directory_pattern_owns_contents(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "src/deep/file.py"), ("@src",))


class TestDeadRulesAndInvalidOwners(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py", "b.py"])
        shadowed = [issue for issue in audit.issues if issue.kind == "shadowed"]
        self.assertEqual([issue.line for issue in shadowed], [1])

    def test_partially_overridden_rule_is_not_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n/a.py @a\n", ["a.py", "b.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "shadowed"], [])

    def test_rule_matching_no_tracked_file_is_reported_as_unmatched(self) -> None:
        audit = audit_codeowners("/gone/ @ghost\n", ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_invalid_owner_handles_are_reported_with_line(self) -> None:
        audit = audit_codeowners("*.md @docs bad_name @org/\n", ["a.md"])
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual((issue.line, issue.kind), (1, "invalid-owner"))
        self.assertIn("bad_name", issue.message)
        self.assertIn("@org/", issue.message)

    def test_valid_owner_forms_are_accepted(self) -> None:
        for token in ("@octocat", "@org/team-name", "dev@example.com", "@a-b"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_owner_forms_are_rejected(self) -> None:
        for token in ("@-lead", "@trail-", "nobody", "@org/", "@a--b", "#x"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_invalid_owner_line_does_not_shadow_or_own_files(self) -> None:
        audit = audit_codeowners("* @all\n*.py @bad-\n", ["a.py"])
        self.assertEqual(audit.owned_paths, ("a.py",))
        self.assertEqual(dict(audit.owner_counts), {"@all": 1})
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.owned_paths, ("src/a", "src/b"))
        self.assertEqual(audit.unowned_paths, ("c",))
        self.assertFalse(audit.ok)

    def test_no_rules_leaves_every_file_unowned(self) -> None:
        audit = audit_codeowners("", ["a.txt"])
        self.assertEqual(audit.unowned_paths, ("a.txt",))
        self.assertEqual(audit.coverage_percent, 0.0)

    def test_duplicate_and_unordered_paths_are_normalized(self) -> None:
        audit = audit_codeowners("* @all\n", ["b/c", "a", "./a", "b\\c"])
        self.assertEqual(audit.owned_paths, ("a", "b/c"))

    def test_escaping_or_absolute_paths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["../x"])
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["/etc/passwd"])

    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta\n/a/ @beta @alpha\n/a/x.py @alpha\n"
        audit = audit_codeowners(content, ["a/x.py", "a/y.py", "b.txt"])
        # a/x.py -> @alpha (line 3); a/y.py -> @beta and @alpha (line 2); b.txt -> @zeta
        self.assertEqual(
            audit.owner_counts, (("@alpha", 2), ("@beta", 1), ("@zeta", 1))
        )
        self.assertEqual(audit.owned_paths, ("a/x.py", "a/y.py", "b.txt"))
        self.assertEqual(audit.unowned_paths, ())

    def test_per_owner_counts_count_each_owned_file_once(self) -> None:
        audit = audit_codeowners("* @x @x\n", ["a", "b", "c"])
        self.assertEqual(audit.owner_counts, (("@x", 3),))

    def test_coverage_percentage_is_owned_share(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("/a @a\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_coverage_is_full_when_all_owned_and_clean(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b"])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_coverage_is_full_for_empty_file_list(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
