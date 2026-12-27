import unittest

from repo_ready.codeowners_audit_d27o9b_169 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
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

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@localhost"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_matches_only_directories(self) -> None:
        self.assertTrue(match_pattern("logs/", "logs/a.txt"))
        self.assertTrue(match_pattern("logs/", "app/logs/deep/a.txt"))
        self.assertFalse(match_pattern("logs/", "logs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/test_?.py", "a/b/test_x.py"))
        self.assertFalse(match_pattern("**/test_?.py", "a/b/test_xy.py"))
        self.assertTrue(match_pattern("src/**/api", "src/v1/v2/api/h.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_rule_order_reversal_changes_owner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.py @ok not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        files = ["src/a.py", "README.md", "setup.cfg", "bin/run"]
        report = audit_coverage("/src/ @core\n*.md @docs\n", files)
        self.assertEqual(report.unowned, ("bin/run", "setup.cfg"))
        self.assertEqual(report.owners["src/a.py"], ("@core",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules_unmatched_and_shadowed(self) -> None:
        content = "*.py @py\n/missing/ @ghost\n* @all\n"
        report = audit_coverage(content, ["a.py", "b.txt"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(OwnerRule(1, "*.py", ("@py",)), "shadowed", (3,)),
                DeadRule(OwnerRule(2, "/missing/", ("@ghost",)), "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bad @also/\n", ["a"])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(1, "bad"), InvalidOwner(1, "@also/"))
        )
        self.assertEqual(report.unowned, ("a",))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n*.py @py @zed\ndocs/ @docs\n"
        files = ["docs/b.md", "x.py", "./y.py", "docs/a.md", "x.py", "z.txt"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, (("@zed", 3), ("@docs", 2), ("@py", 2)))
        self.assertEqual(
            list(report.owners), ["docs/a.md", "docs/b.md", "x.py", "y.py", "z.txt"]
        )
        self.assertEqual(audit_coverage(content, reversed(files)), report)

    def test_coverage_rounding_and_empty_file_list(self) -> None:
        self.assertEqual(audit_coverage("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
