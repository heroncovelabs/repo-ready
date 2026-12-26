import unittest

from repo_ready.codeowners_audit_d25o6a_172 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @doc\n"
        self.assertEqual(
            parse_codeowners(content),
            (Rule(3, "*.py", ("@py-team",)), Rule(4, "\\#notes", ("@doc",))),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (Rule(1, "vendor/", ()),))


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("docs", "docs/a.md"))
        self.assertTrue(pattern_matches("docs", "src/docs/a.md"))
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/docs", "docs/a.md"))
        self.assertFalse(pattern_matches("/docs", "src/docs/a.md"))
        self.assertTrue(pattern_matches("src/docs", "src/docs/a.md"))
        self.assertFalse(pattern_matches("src/docs", "lib/src/docs/a.md"))

    def test_directory_prefix_matches_everything_beneath(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/out/x.o"))
        self.assertFalse(pattern_matches("build/", "build"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**", "src/a/b.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))
        self.assertTrue(pattern_matches("*", "any/depth/file"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestResolveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_ownerless_rule_unsets_owners(self) -> None:
        rules = parse_codeowners("* @default\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_invalid_handles_are_ignored(self) -> None:
        rules = parse_codeowners("* @ok not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "x"), ("@ok",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# rules\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "src/*.py @py @core\n"
        "/missing/ @ghost\n"
        "/scripts/ bad-owner\n"
    )
    FILES = ["src/main.py", "./src/util/io.py", "README.md", "scripts/run.sh", "Makefile"]

    def test_unowned_paths(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(report.unowned, ("Makefile", "scripts/run.sh"))
        self.assertEqual(report.file_owners["src/util/io.py"], ("@core",))
        self.assertEqual(report.file_owners["src/main.py"], ("@py", "@core"))

    def test_dead_rules(self) -> None:
        content = "/src/ @core\nsrc/*.py @py\n/src/util/ @util\n/missing/ @ghost\n"
        report = audit_codeowners(content, ["src/main.py", "src/util/io.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(Rule(1, "/src/", ("@core",)), "shadowed", (2, 3)),
                DeadRule(Rule(4, "/missing/", ("@ghost",)), "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "bad-owner"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(report.owner_counts, {"@core": 2, "@docs": 1, "@py": 1})
        self.assertEqual(list(report.owner_counts), ["@core", "@docs", "@py"])
        self.assertEqual(report.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = audit_codeowners(self.CONTENT, self.FILES)
        backward = audit_codeowners(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(forward, backward)
        self.assertEqual(list(forward.file_owners), sorted(forward.file_owners))

    def test_coverage_rounding_and_empty_file_list(self) -> None:
        report = audit_codeowners("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_codeowners("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
