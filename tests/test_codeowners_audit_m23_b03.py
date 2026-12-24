import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # inline comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                Rule(3, "*.py", ("@py",)),
                Rule(4, "docs/", ("@org/docs", "dev@example.com")),
                Rule(5, "\\#notes", ("@me",)),
                Rule(6, "/empty", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("build", "pkg/build/out.o"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.o"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefixes(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/", "site/docs/index.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("docs/", "docs.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("/lib/**", "lib/a/b.c"))
        self.assertFalse(match_pattern("/lib/**", "src/lib/b.c"))
        self.assertTrue(match_pattern("*", "any/where/file"))

    def test_escaped_hash_and_path_normalisation(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))
        self.assertTrue(match_pattern("/src/", "./src/main.py"))
        self.assertTrue(match_pattern("/src/", "src\\main.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_empty_owner_rule_unassigns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_counts_and_coverage(self) -> None:
        content = "/src/ @core @org/reviewers\n*.md @docs\n"
        files = ["src/b.py", "README.md", "src/a.py", "Makefile", "./src/a.py"]
        report = audit_coverage(content, files)
        self.assertEqual(
            report.owners_by_path,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "src/a.py": ("@core", "@org/reviewers"),
                "src/b.py": ("@core", "@org/reviewers"),
            },
        )
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@core", 2), ("@docs", 1), ("@org/reviewers", 2)],
        )
        self.assertEqual(report.coverage_percent, 75.0)

    def test_coverage_rounding_and_empty_file_list(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n* @default\n/ghost/ @nobody\n/src/ @core\n"
        report = audit_coverage(content, ["src/a.py", "setup.py"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(Rule(1, "*.py", ("@py",)), "shadowed", (2, 4)),
                DeadRule(Rule(3, "/ghost/", ("@nobody",)), "no-match"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok bad-handle\n/src/ @team/ @fine\n"
        report = audit_coverage(content, ["src/a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "@team/")),
        )
        self.assertEqual(report.unowned, ("src/a.py",))
        self.assertEqual(report.dead_rules, ())

    def test_report_is_deterministic(self) -> None:
        content = "* @b @a\n/docs/ @c\n"
        files = ["z.txt", "docs/x.md", "a.txt"]
        self.assertEqual(audit_coverage(content, files), audit_coverage(content, reversed(files)))


if __name__ == "__main__":
    unittest.main()
