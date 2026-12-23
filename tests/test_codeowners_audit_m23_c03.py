import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# global owners\n\n*  @org/core  # inline note\n\\#notes.md @alice\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*", ("@org/core",)),
                OwnerRule(4, "\\#notes.md", ("@alice",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        rules = parse_codeowners("\\#notes.md @alice\n")
        self.assertEqual(resolve_owners(rules, "#notes.md"), ("@alice",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        return OwnerRule(1, pattern, ("@a",)).matches(path)

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(self.match("/build", "build/out.txt"))
        self.assertFalse(self.match("/build", "src/build/out.txt"))
        self.assertTrue(self.match("build", "src/build/out.txt"))
        self.assertTrue(self.match("src/app", "src/app/main.py"))
        self.assertFalse(self.match("src/app", "lib/src/app/main.py"))

    def test_directory_prefixes(self) -> None:
        self.assertTrue(self.match("docs/", "docs/guide/intro.md"))
        self.assertTrue(self.match("docs/", "pkg/docs/readme.md"))
        self.assertFalse(self.match("docs/", "docs"))
        self.assertTrue(self.match("/docs/", "docs/readme.md"))
        self.assertFalse(self.match("/docs/", "pkg/docs/readme.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(self.match("*.js", "web/static/app.js"))
        self.assertFalse(self.match("*.js", "web/app.jsx"))
        self.assertTrue(self.match("docs/*", "docs/intro.md"))
        self.assertFalse(self.match("docs/*", "docs/guide/intro.md"))
        self.assertTrue(self.match("file?.txt", "file1.txt"))
        self.assertFalse(self.match("file?.txt", "file12.txt"))
        self.assertTrue(self.match("**/logs", "a/b/logs/x.log"))
        self.assertTrue(self.match("src/**", "src/a/b/c.py"))
        self.assertTrue(self.match("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(self.match("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertFalse(self.match("src/*.py", "src/a/b.py"))

    def test_paths_are_normalized(self) -> None:
        self.assertTrue(self.match("/src/", "./src/main.py"))
        self.assertTrue(self.match("/src/", "src\\main.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @org/core\n*.py @py-team\n/src/legacy/ @alice\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/core",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py-team",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@alice",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @alice\n*.py @py-team\n* @org/core\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@org/core",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        rules = parse_codeowners("* @org/core\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @org/core\n*.py @py-team not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@org/core",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "/src/ @alice\n"
        "*.md @docs dev@example.com\n"
        "/src/core/ @bob\n"
        "/src/core/ @carol\n"
        "/legacy/ @dave\n"
        "*.cfg @bad_handle\n"
    )
    FILES = [
        "src/core/engine.py",
        "src/util.py",
        "README.md",
        "src/core/engine.py",
        "scripts/run.sh",
        "setup.cfg",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.FILES)

    def test_owners_by_path(self) -> None:
        self.assertEqual(
            self.audit.owners_by_path,
            (
                ("README.md", ("@docs", "dev@example.com")),
                ("scripts/run.sh", ()),
                ("setup.cfg", ()),
                ("src/core/engine.py", ("@carol",)),
                ("src/util.py", ("@alice",)),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("scripts/run.sh", "setup.cfg"))

    def test_dead_rules(self) -> None:
        rules = self.audit.rules
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_rule_winning_some_paths_is_not_dead(self) -> None:
        audit = audit_ownership("* @a\n/src/ @b\n", ["src/x.py", "README"])
        self.assertEqual(audit.dead_rules, ())

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(7, "@bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.audit.owner_file_counts,
            (("@alice", 1), ("@carol", 1), ("@docs", 1), ("dev@example.com", 1)),
        )
        self.assertEqual(self.audit.coverage_percent, 60.0)

    def test_counts_are_deterministic(self) -> None:
        reordered = audit_ownership(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(reordered, self.audit)

    def test_duplicate_owner_counts_once_per_file(self) -> None:
        audit = audit_ownership("* @a @a @b\n", ["x", "y"])
        self.assertEqual(audit.owner_file_counts, (("@a", 2), ("@b", 2)))

    def test_coverage_rounding_and_empty_list(self) -> None:
        audit = audit_ownership("/a/ @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit_ownership("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
