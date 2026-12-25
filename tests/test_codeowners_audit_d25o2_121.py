import unittest

from repo_ready.codeowners_audit_d25o2_121 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py-team  # trailing\n   # indented\n")
        self.assertEqual(rules, [OwnerRule(3, "*.py", ("@py-team",))])

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("/vendor/\n"), [OwnerRule(1, "/vendor/", ())])

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_order_reversed_changes_winner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_unanchored_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\nbuild @builders\n"
        self.assertEqual(owners_of(content, "a/b/build/out.o"), ("@builders",))
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "pkg/docs/index.md"), ("@docs",))

    def test_anchored_matches_only_at_root(self) -> None:
        content = "/build @builders\napps/docs/ @app-docs\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@builders",))
        self.assertEqual(owners_of(content, "lib/build/out.o"), ())
        self.assertEqual(owners_of(content, "apps/docs/a.md"), ("@app-docs",))
        self.assertEqual(owners_of(content, "x/apps/docs/a.md"), ())

    def test_trailing_slash_requires_directory(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())
        self.assertEqual(owners_of("logs/ @ops\n", "app/logs/today.txt"), ("@ops",))

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/guide/a.md"), ())
        self.assertEqual(owners_of("**/tests/** @qa\n", "pkg/tests/unit/t.py"), ("@qa",))
        self.assertEqual(owners_of("file?.txt @f\n", "dir/file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())

    def test_invalid_owner_rule_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @dev\n/src/vendor/\n")
        audit = audit_ownership(rules, ["src/a.py", "src/vendor/lib.py", "README.md", "./src/b.py"])
        self.assertEqual(audit.unowned, ("README.md", "src/vendor/lib.py"))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit.owners_by_path["src/b.py"], ("@dev",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners("*.py @old\n* @all\n/missing/ @ghost\n")
        audit = audit_ownership(rules, ["a.py", "b.md"])
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(rules[0], "shadowed", (2,)), DeadRule(rules[2], "unmatched")),
        )

    def test_invalid_owners_reported(self) -> None:
        rules = parse_codeowners("* @ok bad-handle\n")
        audit = audit_ownership(rules, ["a.txt"])
        self.assertEqual(audit.invalid_owners, (InvalidOwner(1, "bad-handle"),))
        self.assertEqual(audit.unowned, ("a.txt",))
        self.assertEqual(audit.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        rules = parse_codeowners("* @zed\n*.py @amy @zed\n")
        files = ["c.py", "a.md", "b.py"]
        audit = audit_ownership(rules, files)
        self.assertEqual(list(audit.owner_file_counts.items()), [("@amy", 2), ("@zed", 3)])
        self.assertEqual(audit_ownership(rules, reversed(files)), audit)
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_coverage_rounding_and_empty(self) -> None:
        audit = audit_ownership(parse_codeowners("a @x\n"), ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit_ownership([], []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
