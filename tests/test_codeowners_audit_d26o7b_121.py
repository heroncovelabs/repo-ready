import unittest

from repo_ready.codeowners_audit_d26o7b_121 import (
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
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_pattern_leaves_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))

    def test_token_after_inline_comment_is_ignored_even_if_valid(self) -> None:
        rules = parse_codeowners("docs/ #note @ghost dev@example.com\n")
        self.assertEqual(rules[0].owners, ())

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (CodeownersRule(1, "\\#notes", ("@me",)),))
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_later_rule_overrides_earlier_regardless_of_specificity(self) -> None:
        content = "/src/app.js @specific\n* @catch-all\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@catch-all",))

    def test_later_rule_with_no_owners_unassigns_path(self) -> None:
        content = "* @team\n/vendor/ \n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@team",))

    def test_invalid_later_rule_is_skipped_during_resolution(self) -> None:
        content = "* @team\n*.md @not_valid!\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.log @ops\n", "a/b/c/debug.log"), ("@ops",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/build.sh @root\n"
        self.assertEqual(owners_of(content, "build.sh"), ("@root",))
        self.assertEqual(owners_of(content, "tools/build.sh"), ())

    def test_middle_slash_anchors_to_root(self) -> None:
        content = "docs/guide.md @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "vendor/docs/guide.md"), ())

    def test_trailing_slash_matches_directory_at_any_depth(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "app/logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "logs.txt"), ())

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "src/a/b/c.py"), ("@src",))

    def test_final_star_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/api/intro.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "**/secrets/** @sec\n"
        self.assertEqual(owners_of(content, "a/secrets/x/y.txt"), ("@sec",))
        self.assertEqual(owners_of(content, "secrets/k"), ("@sec",))

    def test_star_and_question_do_not_cross_slashes(self) -> None:
        content = "/a?c/*.txt @x\n"
        self.assertEqual(owners_of(content, "abc/d.txt"), ("@x",))
        self.assertEqual(owners_of(content, "abc/d/e.txt"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_owner_forms(self) -> None:
        for token in ("@octocat", "@org/team-name", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_owner_forms(self) -> None:
        for token in ("octocat", "@-bad", "@bad-", "@", "@org/", "not an email@", "@" + "a" * 40):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_rule_reports_invalid_owner_tokens(self) -> None:
        rule = parse_codeowners("*.py @ok notauser\n")[0]
        self.assertEqual(rule.invalid_owners, ("notauser",))

    def test_audit_reports_invalid_owner_with_line(self) -> None:
        audit = audit_codeowners("*.py @ok\n*.md nobody\n", ["a.py", "b.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("b.md",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("line(s) 2", audit.issues[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "* @default\n/src/ @src\n*.py @py\n"
        audit = audit_codeowners(content, ["src/a.py", "src/b.txt", "README.md"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_shadowed_by_unowned_rule_is_dead(self) -> None:
        content = "*.py @py\n*.py\n"
        audit = audit_codeowners(content, ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_invalid_rule_is_not_reported_as_shadowed(self) -> None:
        content = "*.py bad-owner\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnowned(unittest.TestCase):
    def test_unowned_files_are_listed_and_sorted(self) -> None:
        content = "/owned/ @team\n"
        audit = audit_codeowners(content, ["z.txt", "owned/a.py", "a.txt", "owned/a.py"])
        self.assertEqual(audit.owned, ("owned/a.py",))
        self.assertEqual(audit.unowned, ("a.txt", "z.txt"))
        self.assertFalse(audit.ok)

    def test_path_with_no_rules_at_all_is_unowned(self) -> None:
        audit = audit_codeowners("", ["a.py"])
        self.assertEqual(audit.unowned, ("a.py",))
        self.assertEqual(audit.coverage_percent, 0.0)

    def test_paths_are_normalized_before_matching(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src\\a.py", "./src/b.py"])
        self.assertEqual(audit.owned, ("src/a.py", "src/b.py"))

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")

    def test_parent_escape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @x\n", ["../outside.py"])


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta\n*.py @alpha @zeta\n"
        audit = audit_codeowners(content, ["b.py", "a.py", "c.md"])
        self.assertEqual(audit.owner_counts, (("@alpha", 2), ("@zeta", 3)))
        again = audit_codeowners(content, ["c.md", "a.py", "b.py"])
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_owner_counts_exclude_unowned_files(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src/a.py", "docs/b.md"])
        self.assertEqual(audit.owner_counts, (("@s", 1),))

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src/a.py", "src/b.py", "x.md", "y.md"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src/a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_full_coverage_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)

    def test_empty_repository_has_full_coverage(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
