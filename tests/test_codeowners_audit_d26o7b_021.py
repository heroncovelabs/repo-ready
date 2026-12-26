"""Tests for repo_ready.codeowners_audit_d26o7b_021."""

from __future__ import annotations

import unittest

from repo_ready.codeowners_audit_d26o7b_021 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_rules,
    resolve_owners,
)


def _matches(pattern: str, path: str) -> bool:
    return OwnerRule(1, pattern, ("@a",)).matches(path)


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_escapes(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes @doc\ndocs/\n"
        self.assertEqual(
            parse_rules(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes", ("@doc",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal(self) -> None:
        self.assertTrue(_matches("\\#notes", "#notes"))

    def test_owner_validation(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("*.js", "app.js"))
        self.assertTrue(_matches("*.js", "web/src/app.js"))
        self.assertTrue(_matches("build", "build/out.txt"))
        self.assertTrue(_matches("build", "pkg/build/out.txt"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(_matches("/build", "build/out.txt"))
        self.assertFalse(_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(_matches("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_matches_nested_files_only(self) -> None:
        self.assertTrue(_matches("logs/", "logs/a/b.log"))
        self.assertTrue(_matches("logs/", "srv/logs/a.log"))
        self.assertFalse(_matches("logs/", "logs"))
        self.assertFalse(_matches("/logs/", "srv/logs/a.log"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/readme.md"))
        self.assertFalse(_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(_matches("docs/**", "docs/guide/intro.md"))
        self.assertTrue(_matches("**/fixtures", "a/b/fixtures/x.json"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file10.txt"))
        self.assertFalse(_matches("src/*.py", "src/pkg/mod.py"))
        self.assertTrue(_matches("*", "any/deep/file"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_rules("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "tools/x.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_rules("/src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_rules("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_rules("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "x.py"), ("@all",))

    def test_paths_are_normalized(self) -> None:
        rules = parse_rules("/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "./src\\x.py"), ("@src",))


class TestAudit(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "*.md @docs",
            "/src/ @core @org/backend",
            "/src/legacy/ @old",
            "/src/ @core",
            "/missing/ @ghost",
            "*.txt bogus",
            "/src/gen/",
        ]
    )
    FILES = ["src/b.py", "src/legacy/a.py", "README.md", "src/gen/x.py", "tools/t.sh", "src/b.py"]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": ("@docs",),
                "src/b.py": ("@core",),
                "src/gen/x.py": (),
                "src/legacy/a.py": ("@core",),
                "tools/t.sh": (),
            },
        )
        self.assertEqual(list(self.report.owners), sorted(self.report.owners))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("src/gen/x.py", "tools/t.sh"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(2, "/src/", "shadowed", (4, 7)),
                DeadRule(3, "/src/legacy/", "shadowed", (4,)),
                DeadRule(5, "/missing/", "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "*.txt", "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@core": 2, "@docs": 1})
        self.assertEqual(list(self.report.owner_file_counts), ["@core", "@docs"])
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounding_and_empty_inputs(self) -> None:
        report = audit_coverage("a.py @a\n", ["a.py", "b.py", "c.py"])
        self.assertEqual(report.coverage_percent, 33.33)
        empty = audit_coverage("", [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(empty.owner_file_counts, {})

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# only comments\n", ["a.py"])
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
