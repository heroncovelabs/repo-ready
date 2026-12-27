import unittest

from repo_ready.codeowners_audit_d27o9b_084 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
    rule_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_full_line_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py-team\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_token_right_after_pattern_leaves_no_owner(self) -> None:
        rules = parse_codeowners("*.js #not an owner @bad-owner\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_does_not_make_owner_unowned_or_invalid_in_audit(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))
        self.assertEqual(audit.owner_counts, {"@js-owner": 1})

    def test_escaped_hash_pattern_is_a_pattern_not_a_comment(self) -> None:
        rules = parse_codeowners("\\#hashed @owner\n")
        self.assertEqual(rules[0].pattern, "\\#hashed")
        self.assertTrue(rule_matches(rules[0].pattern, "#hashed"))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/docs-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octocat"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedenceAndMatching(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "tools/x.py"), ("@py",))

    def test_later_rule_without_owners_makes_path_unowned(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "app/main.c"), ("@team",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(rule_matches("build.log", "build.log"))
        self.assertTrue(rule_matches("build.log", "a/b/build.log"))
        self.assertFalse(rule_matches("build.log", "build.log.txt"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(rule_matches("/docs/*.md", "docs/a.md"))
        self.assertFalse(rule_matches("/docs/*.md", "pkg/docs/a.md"))
        self.assertTrue(rule_matches("docs/*.md", "docs/a.md"))
        self.assertFalse(rule_matches("docs/*.md", "pkg/docs/a.md"))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        self.assertTrue(rule_matches("/src/", "src/deep/file.py"))
        self.assertTrue(rule_matches("docs/", "a/docs/b/c.md"))
        self.assertFalse(rule_matches("/src/", "src"))

    def test_single_star_does_not_cross_slash_but_double_star_does(self) -> None:
        self.assertFalse(rule_matches("/a/*.py", "a/b/c.py"))
        self.assertTrue(rule_matches("/a/**/*.py", "a/b/c/d.py"))
        self.assertTrue(rule_matches("/a/**/*.py", "a/d.py"))
        self.assertTrue(rule_matches("?.txt", "x.txt"))
        self.assertFalse(rule_matches("?.txt", "xy.txt"))

    def test_resolution_ignores_leading_slash_and_dot_slash(self) -> None:
        rules = parse_codeowners("/lib/ @lib\n")
        self.assertEqual(resolve_owners(rules, "./lib/x.py"), ("@lib",))
        self.assertEqual(resolve_owners(rules, "/lib/x.py"), ("@lib",))


class TestAuditDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_dead(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
        dead = [i for i in audit.issues if i.kind == "dead-rule"]
        self.assertEqual([i.line for i in dead], [1])
        self.assertIn("line(s) 2", dead[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "*.py @early\n/src/*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "src/b.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "dead-rule"], [])

    def test_invalid_owner_is_reported_and_rule_is_skipped(self) -> None:
        content = "*.py @good\n*.py notanowner\n"
        audit = audit_codeowners(content, ["a.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(owners_of(content, "a.py"), ("@good",))

    def test_unowned_files_are_listed_and_lower_coverage(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["src/a.py", "README.md", "src/a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertFalse(audit.ok)

    def test_empty_tracked_list_has_full_coverage(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.total, 0)
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertTrue(audit.ok)


class TestCounts(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n/src/ @alpha @beta\n/docs/ @alpha\n"
        paths = ["src/x.py", "docs/a.md", "docs/b.md", "top.txt", "src/y.py"]
        first = audit_codeowners(content, paths)
        second = audit_codeowners(content, list(reversed(paths)))
        self.assertEqual(first.owner_counts, {"@alpha": 4, "@beta": 2, "@zed": 1})
        self.assertEqual(list(first.owner_counts), ["@alpha", "@beta", "@zed"])
        self.assertEqual(first.owned, second.owned)
        self.assertEqual(first.owner_counts, second.owner_counts)

    def test_coverage_percentage_is_rounded(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
