import unittest

from repo_ready.codeowners_audit_d27o9b_045 import (
    audit_codeowners,
    is_valid_owner,
    match_rule,
    parse_codeowners,
    resolve_owners,
)


def owners(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n  # indented comment\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner_or_an_error(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owners_by_path["a.js"], ("@js-owner",))

    def test_rule_with_only_inline_comment_has_no_owners(self) -> None:
        rules = parse_codeowners("*.md #no owner here @bad-owner-\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())
        audit = audit_codeowners("*.md #no owner here @bad-owner-\n", ["README.md"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.unowned, ("README.md",))

    def test_escaped_hash_pattern_matches_literal_hash_file(self) -> None:
        self.assertTrue(match_rule("\\#notes.txt", "#notes.txt"))
        self.assertEqual(owners("\\#notes.txt @docs\n", "#notes.txt"), ("@docs",))

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@github/core-team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner("notanowner"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners(content, "src/a.py"), ("@src",))
        self.assertEqual(owners(content, "lib/a.py"), ("@py",))
        self.assertEqual(owners(content, "lib/a.txt"), ("@all",))

    def test_later_rule_overrides_earlier_even_if_less_specific(self) -> None:
        content = "/src/gen/ @gen\n/src/ @src\n"
        self.assertEqual(owners(content, "src/gen/x.py"), ("@src",))

    def test_empty_owner_rule_makes_matching_files_unowned(self) -> None:
        content = "* @all\ndocs/\n"
        self.assertEqual(owners(content, "docs/a.md"), ())
        self.assertEqual(owners(content, "code/a.py"), ("@all",))

    def test_invalid_owner_rule_is_skipped_when_resolving(self) -> None:
        content = "* @all\n*.py @bad_owner\n"
        self.assertEqual(owners(content, "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_rule("app.log", "a/b/app.log"))
        self.assertTrue(match_rule("app.log", "app.log"))
        self.assertFalse(match_rule("app.log", "a/app.log.bak"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_rule("/build", "build/x.o"))
        self.assertFalse(match_rule("/build", "src/build/x.o"))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        self.assertTrue(match_rule("docs/api", "docs/api/index.md"))
        self.assertFalse(match_rule("docs/api", "x/docs/api/index.md"))

    def test_directory_pattern_owns_contents_at_any_depth(self) -> None:
        self.assertTrue(match_rule("logs/", "a/logs/x.txt"))
        self.assertFalse(match_rule("logs/", "logs.txt"))

    def test_star_does_not_cross_directories(self) -> None:
        self.assertTrue(match_rule("docs/*", "docs/a.md"))
        self.assertFalse(match_rule("docs/*", "docs/sub/a.md"))
        self.assertFalse(match_rule("*.md", "docs/a.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_rule("**/secret.key", "a/b/secret.key"))
        self.assertTrue(match_rule("docs/**", "docs/a/b.md"))


class TestDeadRules(unittest.TestCase):
    def test_rule_fully_shadowed_by_later_rule_is_dead(self) -> None:
        audit = audit_codeowners("/src/gen/ @gen\n/src/ @src\n", ["src/gen/a.py", "src/b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "dead")])
        self.assertIn("overridden by line(s) 2", audit.issues[0].message)

    def test_rule_matching_no_file_is_dead(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "dead")])
        self.assertIn("matches no tracked file", audit.issues[0].message)

    def test_rule_winning_some_file_is_not_dead(self) -> None:
        audit = audit_codeowners("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_issue_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertFalse(audit.ok)


class TestUnownedAndCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "README.md", "src/b.py"])
        self.assertEqual(audit.unowned, ("README.md",))

    def test_paths_are_deduplicated_and_normalized(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["./a.py", "a.py", "b\\c.py"])
        self.assertEqual(sorted(audit.owners_by_path), ["a.py", "b/c.py"])

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alice @bob\n"
        audit = audit_codeowners(content, ["b.txt", "a.py", "c.py"])
        self.assertEqual(list(audit.owner_counts), ["@alice", "@bob", "@zed"])
        self.assertEqual(audit.owner_counts, {"@alice": 2, "@bob": 2, "@zed": 1})

    def test_owner_count_ignores_duplicate_owner_on_one_rule(self) -> None:
        audit = audit_codeowners("*.py @alice @alice\n", ["a.py"])
        self.assertEqual(audit.owner_counts, {"@alice": 1})

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.txt"])
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertFalse(audit.ok)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_coverage_is_full_when_no_files(self) -> None:
        audit = audit_codeowners("*.py @py\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.total_files, 0)


if __name__ == "__main__":
    unittest.main()
