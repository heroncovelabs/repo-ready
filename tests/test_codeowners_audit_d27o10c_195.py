import unittest

from repo_ready.codeowners_audit_d27o10c_195 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n   \n*.py @py\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*.py")])

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_only_owner_position_gives_no_owners_and_no_invalid(self) -> None:
        rules = parse_codeowners("*.js #not @an-owner\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(rules[0].invalid_owners, ())

    def test_escaped_hash_pattern_is_literal(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))
        self.assertFalse(pattern_matches("\\#notes", "notes"))

    def test_owner_handle_validation(self) -> None:
        for token in ["@user", "@org/team", "dev@example.com", "@a-b"]:
            self.assertTrue(is_valid_owner(token), token)
        for token in ["user", "@", "@-bad", "@org/", "@org/team/x", "a@b"]:
            self.assertFalse(is_valid_owner(token), token)


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/a.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_in_file_decides_not_specificity(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n* @all\n", "src/a.py"), ("@all",))

    def test_owner_less_winner_leaves_path_unowned(self) -> None:
        self.assertEqual(owners_of("* @all\ndocs/\n", "docs/a.md"), ())
        self.assertEqual(owners_of("* @all\ndocs/\n", "src/a.py"), ("@all",))

    def test_invalid_owner_rule_is_skipped_for_resolution(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md @docs bad\n", "a.md"), ("@all",))


class AnchoringTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/x.txt"))
        self.assertTrue(pattern_matches("build", "a/b/build"))
        self.assertTrue(pattern_matches("*.log", "deep/dir/x.log"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/x.txt"))
        self.assertFalse(pattern_matches("/build", "a/build/x.txt"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/a.md"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/a.md"))

    def test_trailing_slash_is_dir_only_and_unanchored_when_bare(self) -> None:
        self.assertTrue(pattern_matches("logs/", "a/logs/x.txt"))
        self.assertFalse(pattern_matches("logs/", "logs"))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertFalse(pattern_matches("/*.py", "pkg/a.py"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("src/**", "src/a/b/c.py"))
        self.assertTrue(pattern_matches("**/test", "x/y/test/t.py"))
        self.assertTrue(pattern_matches("a/**/b", "a/x/y/b"))
        self.assertTrue(pattern_matches("a/**/b", "a/b"))


class AuditTests(unittest.TestCase):
    def test_unowned_files_are_reported(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_shadowed_dead_rule_is_reported(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/gen/b.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_rule_matching_no_tracked_path_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_partly_overridden_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("*.py @py\n/a.py @a\n", ["a.py", "b.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported_with_line(self) -> None:
        audit = audit_codeowners("# c\n* @ok\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(3, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.md",))

    def test_inline_comment_produces_no_invalid_owner_issue(self) -> None:
        audit = audit_codeowners("*.js @js-owner #This is an inline comment.\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertTrue(audit.ok)

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @bob @alice\n"
        paths = ["b.py", "a.py", "c.txt", "a.py"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(
            [(c.owner, c.files) for c in audit.owner_counts],
            [("@alice", 2), ("@bob", 2), ("@zed", 1)],
        )
        self.assertEqual(audit.owned, ("a.py", "b.py", "c.txt"))
        again = audit_codeowners(content, reversed(paths))
        self.assertEqual(audit.owner_counts, again.owner_counts)

    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("* @x\n", ["a", "b", "c"]).coverage_percent, 100.0)

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("* @x\n", ["./a.py", "a.py", "/a.py"])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(audit.total, 1)


if __name__ == "__main__":
    unittest.main()
