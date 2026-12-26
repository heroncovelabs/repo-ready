import unittest

from repo_ready.codeowners_audit_d26o7b_172 import (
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
    def test_skips_blank_and_full_line_comments(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))

    def test_comment_directly_after_rule_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))

    def test_hash_glued_to_owner_ends_owner_list(self) -> None:
        rules = parse_codeowners("*.js @a#note @b\n")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_escaped_hash_pattern_is_kept(self) -> None:
        rules = parse_codeowners("\\#notes @me\n")
        self.assertEqual(rules, (CodeownersRule(1, "\\#notes", ("@me",)),))
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_inline_comment_produces_no_invalid_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].invalid_owners, ())


class TestOwnerValidation(unittest.TestCase):
    def test_accepts_user_team_and_email(self) -> None:
        for token in ("@octocat", "@org/team-a", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_rejects_malformed_handles(self) -> None:
        for token in ("@", "octocat", "@-bad", "@bad-", "@a--b", "@org/", "a@b", "@" + "x" * 40):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/a.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_later_unrelated_rule_does_not_override(self) -> None:
        content = "*.py @py\n*.md @docs\n"
        self.assertEqual(owners_of(content, "a.py"), ("@py",))

    def test_empty_owner_rule_clears_ownership(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/x.js"), ())
        self.assertEqual(owners_of(content, "src/x.js"), ("@all",))

    def test_invalid_owner_rule_is_skipped_for_resolution(self) -> None:
        content = "* @all\n*.py not-an-owner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "docs @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "x/y/docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "mydocs/a.md"), ())

    def test_leading_slash_anchors_at_root(self) -> None:
        content = "/docs @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "x/docs/a.md"), ())

    def test_slash_inside_pattern_anchors(self) -> None:
        content = "src/app @app\n"
        self.assertEqual(owners_of(content, "src/app/main.py"), ("@app",))
        self.assertEqual(owners_of(content, "other/src/app/main.py"), ())

    def test_unanchored_glob_matches_any_depth(self) -> None:
        content = "*.log @ops\n"
        self.assertEqual(owners_of(content, "a/b/c.log"), ("@ops",))
        self.assertEqual(owners_of(content, "c.logs"), ())

    def test_glob_does_not_cross_slash(self) -> None:
        content = "src/*.py @src\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_of(content, "src/deep/a.py"), ())

    def test_final_glob_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/build/troubleshoot.md"), ())

    def test_trailing_slash_matches_only_directory_contents(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out/x.js"), ("@build",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "src/**/test @qa\n**/gen/** @gen\n"
        self.assertEqual(owners_of(content, "src/test/a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/a/b/test/c.py"), ("@qa",))
        self.assertEqual(owners_of(content, "x/gen/deep/f.txt"), ("@gen",))
        self.assertEqual(owners_of(content, "x/gen"), ())

    def test_question_mark_matches_one_char(self) -> None:
        content = "file?.txt @q\n"
        self.assertEqual(owners_of(content, "file1.txt"), ("@q",))
        self.assertEqual(owners_of(content, "file12.txt"), ())

    def test_normalize_path(self) -> None:
        self.assertEqual(normalize_path("./src/a.py"), "src/a.py")
        self.assertEqual(normalize_path("/src/a.py"), "src/a.py")


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        content = "*.py @py\n"
        audit = audit_codeowners(content, ["a.py", "README.md", "b/c.txt"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.unowned, ("README.md", "b/c.txt"))
        self.assertFalse(audit.ok)

    def test_shadowed_dead_rule_is_reported(self) -> None:
        content = "*.py @first\n*.py @second\n"
        audit = audit_codeowners(content, ["a.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_unmatched_rule_is_reported(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "unmatched")])

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("# c\n*.py @ok @bad_handle!\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertIn("@bad_handle!", audit.issues[0].message)

    def test_invalid_rule_does_not_shadow_valid_rule(self) -> None:
        content = "*.py @ok\n*.py not valid\n"
        audit = audit_codeowners(content, ["a.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.py",))

    def test_inline_comment_in_audit_has_no_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertTrue(audit.ok)

    def test_owner_counts_are_sorted_and_multi_owner_aware(self) -> None:
        content = "* @zeta\n*.py @alpha @zeta\n"
        audit = audit_codeowners(content, ["b.md", "a.py", "a.py", "c.py"])
        self.assertEqual(audit.owner_counts, (("@alpha", 2), ("@zeta", 3)))
        self.assertEqual(audit.total, 3)

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_with_no_files_is_full(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())

    def test_fully_owned_clean_audit_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertTrue(audit.ok)
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_audit_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n"
        first = audit_codeowners(content, ["z.py", "a.md", "m.py"])
        second = audit_codeowners(content, ["m.py", "z.py", "a.md", "m.py"])
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
