import unittest

from repo_ready.codeowners_audit_d26o8a_045 import (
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
    def test_skips_comments_blank_lines_and_trailing_comments(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py-team  # python\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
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
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "dev@localhost"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "src/ @src\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@everyone",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build/", "build/out.o"))
        self.assertTrue(match_pattern("build/", "pkg/build/out.o"))
        self.assertTrue(match_pattern("*.md", "a/b/c.md"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build/", "build/out.o"))
        self.assertFalse(match_pattern("/build/", "pkg/build/out.o"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertTrue(match_pattern("/src", "src/a/b.py"))
        self.assertTrue(match_pattern("src/", "src/a/b.py"))
        self.assertFalse(match_pattern("src/", "src"))
        self.assertTrue(match_pattern("src", "src"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_pattern("**/logs", "x/y/logs/today.txt"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/z.txt"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/b/c/z.txt"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# team ownership\n"
        "*.py @py\n"
        "/src/ @org/core\n"
        "/legacy/ @old\n"
        "/src/*.py @org/core\n"
        "*.js not-a-handle @web\n"
        "docs/ @org/docs dev@example.com\n"
    )
    PATHS = [
        "src/app.py",
        "src/util.py",
        "tools/run.py",
        "docs/index.md",
        "README.md",
        "web/app.js",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_assignments_and_unowned_files(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": (),
                "docs/index.md": ("@org/docs", "dev@example.com"),
                "src/app.py": ("@org/core",),
                "src/util.py": ("@org/core",),
                "tools/run.py": ("@py",),
                "web/app.js": (),
            },
        )
        self.assertEqual(self.report.unowned, ("README.md", "web/app.js"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(3, "/src/", "shadowed", (5,)),
                DeadRule(4, "/legacy/", "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_counts.items()),
            [("@org/core", 2), ("@org/docs", 1), ("@py", 1), ("dev@example.com", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_result_is_deterministic_and_deduplicated(self) -> None:
        shuffled = list(reversed(self.PATHS)) + ["src/app.py", "src\\util.py"]
        self.assertEqual(audit_coverage(self.CONTENT, shuffled), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @everyone\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))


if __name__ == "__main__":
    unittest.main()
