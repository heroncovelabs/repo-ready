import unittest

from repo_ready.codeowners_audit_d27o10c_119 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual(rules, (CodeownersRule(4, "*.py", ("@py",)),))

    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_hash_token_directly_after_pattern_leaves_no_owner(self) -> None:
        rules = parse_codeowners("*.js #no owner here @x\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_is_not_reported_as_invalid_owner_in_audit(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_pattern_is_a_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_invalid_owner_handles_are_detected(self) -> None:
        self.assertTrue(is_valid_owner("@octo-cat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        for bad in ("octo", "@-bad", "@bad-", "@org/", "@a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(bad), bad)
        rule = parse_codeowners("*.md @docs not-an-owner\n")[0]
        self.assertEqual(rule.invalid_owners, ("not-an-owner",))

    def test_normalize_path_rejects_escapes_and_absolute_paths(self) -> None:
        self.assertEqual(normalize_path("src\\a.py"), "src/a.py")
        with self.assertRaises(ValueError):
            normalize_path("/etc/passwd")
        with self.assertRaises(ValueError):
            normalize_path("../outside")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_rule_is_ignored_when_resolving(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_matching_rule_means_no_owner(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.log", "a/b/c.log"))
        self.assertTrue(match_pattern("build", "x/build/y.txt"))

    def test_pattern_with_inner_slash_is_anchored_to_root(self) -> None:
        self.assertTrue(match_pattern("docs/guide.md", "docs/guide.md"))
        self.assertFalse(match_pattern("docs/guide.md", "x/docs/guide.md"))

    def test_leading_slash_anchors_pattern_to_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/", "docsx/a.md"))

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("docs/*.md", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("apps/**", "apps/x/y/z.ts"))
        self.assertTrue(match_pattern("a/**/z.ts", "a/x/y/z.ts"))

    def test_anchored_rule_does_not_match_nested_copy(self) -> None:
        content = "/config.yml @root\n"
        self.assertEqual(owners_of(content, "config.yml"), ("@root",))
        self.assertEqual(owners_of(content, "pkg/config.yml"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        audit = audit_codeowners("/src/ @team\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_fully_owned_repository_is_ok(self) -> None:
        audit = audit_codeowners("* @all\n", ["a", "b/c"])
        self.assertEqual(audit.unowned, ())
        self.assertTrue(audit.ok)

    def test_shadowed_dead_rule_is_reported(self) -> None:
        content = "*.py @early\n* @late\n"
        audit = audit_codeowners(content, ["a.py", "b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_nothing_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "*.py @py\n/a.py @override\n"
        audit = audit_codeowners(content, ["a.py", "b.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_issue_reported_with_line(self) -> None:
        audit = audit_codeowners("*.py @ok\n*.md @bad!\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertEqual(audit.unowned, ("a.md",))

    def test_per_owner_counts_are_deterministic(self) -> None:
        content = "* @zeta\n*.py @alpha @zeta\n"
        audit = audit_codeowners(content, ["b.txt", "z.py", "a.py", "a.py"])
        self.assertEqual(audit.owner_counts, (("@alpha", 2), ("@zeta", 3)))
        again = audit_codeowners(content, ["a.py", "z.py", "b.txt"])
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_of_empty_repository_is_full(self) -> None:
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)

    def test_coverage_is_rounded_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
