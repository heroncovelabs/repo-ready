import unittest

from repo_ready.codeowners_audit_d26o8a_069 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# top comment\n\n*.py @py  # trailing\n\\#notes @docs\ndocs/\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_owner_handles(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def owners(self, content: str, path: str) -> tuple[str, ...]:
        return resolve_owners(parse_codeowners(content), path)

    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(self.owners(content, "README.md"), ("@all",))
        self.assertEqual(self.owners(content, "web/app.js"), ("@js",))
        self.assertEqual(self.owners(content, "src/app.js"), ("@src",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        content = "/src/ @src\n* @all\n"
        self.assertEqual(self.owners(content, "src/app.js"), ("@all",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(self.owners(content, "build/out.txt"), ("@build",))
        self.assertEqual(self.owners(content, "pkg/build/out.txt"), ("@build",))
        self.assertEqual(self.owners(content, "build"), ())

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for content in ("/build/ @build\n", "/build @build\n"):
            self.assertEqual(self.owners(content, "build/out.txt"), ("@build",))
            self.assertEqual(self.owners(content, "pkg/build/out.txt"), ())
        self.assertEqual(self.owners("src/lib @lib\n", "a/src/lib/x.py"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/logs @logs\napps/**/test_?.py @qa\n"
        self.assertEqual(self.owners(content, "docs/a.md"), ("@docs",))
        self.assertEqual(self.owners(content, "docs/sub/a.md"), ())
        self.assertEqual(self.owners(content, "x/y/logs/a.log"), ("@logs",))
        self.assertEqual(self.owners(content, "apps/test_1.py"), ("@qa",))
        self.assertEqual(self.owners(content, "apps/a/b/test_2.py"), ("@qa",))
        self.assertEqual(self.owners(content, "apps/a/test_10.py"), ())

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(self.owners("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(self.owners("* @all\n*.py nobody\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("/src/ @src\n", ["src/a.py", "README.md", "setup.py"])
        self.assertEqual(report.unowned, ("README.md", "setup.py"))
        self.assertEqual(report.assignments["src/a.py"], ("@src",))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n* @all\n/missing/ @ghost\n/src/ @src\n"
        report = audit_coverage(content, ["src/a.py", "b.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (2, 4)),
                DeadRule(3, "/missing/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @src\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @all bad-handle @ok/team\n", ["a.txt"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(1, "*", "bad-handle"),))
        self.assertEqual(report.unowned, ("a.txt",))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @zed\n"
        files = ["b.py", "a.py", "a.py", "./c.txt"]
        report = audit_coverage(content, files)
        self.assertEqual(list(report.owner_counts.items()), [("@amy", 2), ("@zed", 3)])
        self.assertEqual(list(report.assignments), ["a.py", "b.py", "c.txt"])
        self.assertEqual(report, audit_coverage(content, reversed(files)))
        self.assertEqual(report.coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
