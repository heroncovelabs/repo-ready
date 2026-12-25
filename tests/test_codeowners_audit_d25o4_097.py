import unittest

from repo_ready.codeowners_audit_d25o4_097 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out.o"))
        self.assertTrue(match_pattern("build/", "src/build/out.o"))
        self.assertTrue(match_pattern("*.md", "docs/deep/guide.md"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.o"))
        self.assertFalse(match_pattern("/build/", "src/build/out.o"))
        self.assertTrue(match_pattern("src/build", "src/build/out.o"))
        self.assertFalse(match_pattern("src/build", "lib/src/build/out.o"))

    def test_directory_prefix_owns_descendants(self) -> None:
        self.assertTrue(match_pattern("/docs", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("/docs", "docsite/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/guide.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/guide.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/guide.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertFalse(match_pattern("*.py", "src/app.pyc"))


class TestOwners(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "x" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# defaults\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "*.rb @ruby\n"
        "/src/legacy/ @old\n"
        "/src/legacy/ @archive bad-handle\n"
    )
    PATHS = ["src/app.py", "src/legacy/run.py", "scripts/tool.py", "README.md", "./src/app.py"]

    def test_unowned_and_assignments(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.assignments,
            (
                ("README.md", ()),
                ("scripts/tool.py", ("@py",)),
                ("src/app.py", ("@core", "@py")),
                ("src/legacy/run.py", ("@archive", "bad-handle")),
            ),
        )
        self.assertEqual(audit.unowned, ("README.md",))

    def test_dead_rules(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(OwnerRule(4, "*.rb", ("@ruby",)), "unmatched"),
                DeadRule(OwnerRule(5, "/src/legacy/", ("@old",)), "shadowed", (6,)),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertNotIn(2, [dead.rule.line for dead in audit.dead_rules])
        self.assertNotIn(3, [dead.rule.line for dead in audit.dead_rules])

    def test_invalid_owners(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.owner_counts,
            (("@archive", 1), ("@core", 1), ("@py", 2), ("bad-handle", 1)),
        )
        self.assertEqual(audit.coverage_percent, 75.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            audit_ownership(self.CONTENT, self.PATHS),
            audit_ownership(self.CONTENT, list(reversed(self.PATHS))),
        )

    def test_coverage_rounding_and_empty(self) -> None:
        self.assertEqual(audit_ownership("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_ownership("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
