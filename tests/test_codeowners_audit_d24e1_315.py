import unittest

from repo_ready.codeowners_audit_d24e1_315 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # inline comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs", "dev@example.com")),
                CodeownersRule(5, "\\#notes", ("@me",)),
                CodeownersRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("src/lib", "src/lib/a.py"))
        self.assertFalse(match_pattern("src/lib", "pkg/src/lib/a.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("docs/", "documentation/a.md"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("v?.txt", "v10.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "tools/a.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @py not-a-handle\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        audit = audit_codeowners("src/ @src\n", ["src/a.py", "README.md", "setup.py"])
        self.assertEqual(audit.unowned, ("README.md", "setup.py"))
        self.assertEqual(audit.assignments["src/a.py"], ("@src",))
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @py @zed\ndocs/ @docs\n"
        files = ["b.py", "a.py", "docs/x.md", "Makefile", "a.py"]
        audit = audit_codeowners(content, files)
        self.assertEqual(audit.owner_file_counts, {"@docs": 1, "@py": 2, "@zed": 3})
        self.assertEqual(list(audit.owner_file_counts), ["@docs", "@py", "@zed"])
        self.assertEqual(audit.total_files, 4)
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit, audit_codeowners(content, reversed(files)))

    def test_dead_rules(self) -> None:
        content = "*.py @py\n* @all\n/missing/ @ghost\n"
        audit = audit_codeowners(content, ["a.py", "b.md"])
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (2,)),
                DeadRule(3, "/missing/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("*.py @py\nsrc/ @src\n", ["a.py", "src/b.py"])
        self.assertEqual(audit.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        audit = audit_codeowners("* @ok bad-handle @-nope\n", ["a.txt"])
        self.assertEqual(
            audit.invalid_owners,
            (InvalidOwner(1, "*", "bad-handle"), InvalidOwner(1, "*", "@-nope")),
        )
        self.assertEqual(audit.unowned, ("a.txt",))
        self.assertEqual(audit.coverage_percent, 0.0)

    def test_empty_file_list(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
