import unittest

from repo_ready.codeowners_audit_d26o7a_121 import (
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParser(unittest.TestCase):
    def test_skips_blank_and_full_line_comments(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py-team",)),))

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_without_owner_yields_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here @ghost\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_is_not_reported_as_invalid_owner(self) -> None:
        audit = audit_codeowners("*.js @js-owner #bad-token!!\n", ["a.js"])
        self.assertEqual(audit.invalid_owners, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("not-an-owner"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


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

    def test_invalid_owner_line_is_skipped_in_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("config.yml", "config.yml"))
        self.assertTrue(match_pattern("config.yml", "a/b/config.yml"))
        self.assertFalse(match_pattern("config.yml", "a/config.yml.bak"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build.sh", "build.sh"))
        self.assertFalse(match_pattern("/build.sh", "tools/build.sh"))
        self.assertTrue(match_pattern("tools/build.sh", "tools/build.sh"))
        self.assertFalse(match_pattern("tools/build.sh", "x/tools/build.sh"))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs", "docs/a.md"))
        self.assertTrue(match_pattern("/docs/", "docs/a.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("docs/", "src/docs.md"))

    def test_trailing_star_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/index.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/index.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("apps/**", "apps/web/x.ts"))
        self.assertFalse(match_pattern("apps/**", "apps"))

    def test_star_and_question_do_not_cross_slash(self) -> None:
        self.assertFalse(match_pattern("src/*.py", "src/pkg/mod.py"))
        self.assertTrue(match_pattern("src/?.py", "src/a.py"))
        self.assertFalse(match_pattern("src/?.py", "src/ab.py"))


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        content = "/src/ @team-a\n/src/app.py @team-b\n"
        audit = audit_codeowners(content, ["src/app.py"])
        self.assertEqual(len(audit.dead_rules), 1)
        dead = audit.dead_rules[0]
        self.assertEqual((dead.line, dead.pattern, dead.reason), (1, "/src/", "shadowed"))
        self.assertEqual(dead.overridden_by, (2,))

    def test_partially_used_rule_is_not_dead(self) -> None:
        content = "* @default\n/src/ @team-a\n/src/app.py @team-b\n"
        audit = audit_codeowners(content, ["src/app.py", "src/util.py", "README.md"])
        self.assertEqual([d.line for d in audit.dead_rules], [])

    def test_rule_matching_no_tracked_path_is_dead(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(len(audit.dead_rules), 1)
        self.assertEqual(audit.dead_rules[0].reason, "no-match")
        self.assertEqual(audit.dead_rules[0].overridden_by, ())

    def test_invalid_owner_rule_is_not_reported_as_dead(self) -> None:
        audit = audit_codeowners("*.py bad-owner\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(len(audit.invalid_owners), 1)
        self.assertEqual(audit.invalid_owners[0].owner, "bad-owner")
        self.assertEqual(audit.invalid_owners[0].line, 1)


class TestAudit(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @team\n"
        audit = audit_codeowners(content, ["src/a.py", "README.md", "src/a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_cleared_path_is_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/x.c", "main.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("main.c",))

    def test_owner_counts_are_deterministic_and_sorted(self) -> None:
        content = "* @zeta @alpha\n*.md @alpha\n"
        paths = ["b.py", "a.md", "c.py", "a.py"]
        first = audit_codeowners(content, paths).owner_counts
        second = audit_codeowners(content, list(reversed(paths))).owner_counts
        self.assertEqual(first, {"@alpha": 4, "@zeta": 3})
        self.assertEqual(list(first), ["@alpha", "@zeta"])
        self.assertEqual(first, second)

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage_percent, 50.0)

    def test_coverage_with_thirds_is_rounded(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_coverage_with_no_paths_is_full(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, {})

    def test_clean_repository_is_ok(self) -> None:
        audit = audit_codeowners("* @default\n", ["a.py", "docs/b.md"])
        self.assertTrue(audit.ok)
        self.assertEqual(audit.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
