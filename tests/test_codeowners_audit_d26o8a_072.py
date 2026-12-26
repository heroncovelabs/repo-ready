import unittest

from repo_ready.codeowners_audit_d26o8a_072 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@" + "a" * 40, "@org/", "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @builder\n*.md @writer\n"
        self.assertEqual(owners_of(content, "build/out.bin"), ("@builder",))
        self.assertEqual(owners_of(content, "pkg/build/out.bin"), ("@builder",))
        self.assertEqual(owners_of(content, "a/b/README.md"), ("@writer",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        content = "/build/ @builder\nsrc/app @app\n"
        self.assertTrue(parse_codeowners(content)[0].anchored)
        self.assertEqual(owners_of(content, "build/out.bin"), ("@builder",))
        self.assertEqual(owners_of(content, "pkg/build/out.bin"), ())
        self.assertEqual(owners_of(content, "src/app/main.py"), ("@app",))
        self.assertEqual(owners_of(content, "lib/src/app/main.py"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "logs/today.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\nsrc/**/test_?.py @qa\nassets/** @design\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/api/index.md"), ())
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())
        self.assertEqual(owners_of(content, "assets/img/logo.png"), ("@design",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "main.py"), ("@everyone",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# team ownership\n"
        "*.py @py\n"
        "/docs/ @docs dev@example.com\n"
        "/src/ @core\n"
        "/missing/ @ghost\n"
        "/tools/ bad-handle\n"
    )
    PATHS = ["src/a.py", "src/b.py", "docs/guide.md", "README", "scripts/run.py", "src/a.py"]

    def test_unowned_paths_and_coverage(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.unowned, ("README",))
        self.assertEqual(audit.coverage_percent, 80.0)
        self.assertEqual(audit.owners["src/a.py"], ("@core",))
        self.assertEqual(audit.owners["scripts/run.py"], ("@py",))

    def test_dead_rules(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(rules[3], "unmatched"),),
        )
        shadowing = audit_ownership("/src/a.py @alice\n/src/ @core\n", ["src/a.py", "src/b.py"])
        self.assertEqual(
            shadowing.dead_rules,
            (DeadRule(OwnerRule(1, "/src/a.py", ("@alice",)), "shadowed", (2,)),),
        )

    def test_invalid_owner_handles(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_file_counts_are_deterministic(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.owner_file_counts,
            (("@core", 2), ("@docs", 1), ("@py", 1), ("dev@example.com", 1)),
        )
        reordered = audit_ownership(self.CONTENT, list(reversed(self.PATHS)))
        self.assertEqual(reordered, audit)

    def test_empty_path_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @everyone\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())


if __name__ == "__main__":
    unittest.main()
