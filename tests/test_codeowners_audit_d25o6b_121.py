import unittest

from repo_ready.codeowners_audit_d25o6b_121 import (
    DeadRule,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    matches_pattern,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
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

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(matches_pattern("\\#notes", "#notes"))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(matches_pattern("build", "build/out.txt"))
        self.assertTrue(matches_pattern("build", "src/build/out.txt"))
        self.assertTrue(matches_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(matches_pattern("/build", "build/out.txt"))
        self.assertFalse(matches_pattern("/build", "src/build/out.txt"))
        self.assertTrue(matches_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(matches_pattern("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_owns_nested_files_only(self) -> None:
        self.assertTrue(matches_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(matches_pattern("docs/", "docs"))
        self.assertFalse(matches_pattern("docs/", "docsite/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(matches_pattern("docs/*", "docs/a.md"))
        self.assertFalse(matches_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(matches_pattern("src/**/test_?.py", "src/a/b/test_x.py"))
        self.assertTrue(matches_pattern("src/**/test_?.py", "src/test_x.py"))
        self.assertFalse(matches_pattern("src/*.py", "src/pkg/mod.py"))
        self.assertTrue(matches_pattern("logs/**", "logs/2026/01/app.log"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @python\nsrc/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "src/legacy/ @legacy\n*.py @python\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@python",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @python bad!handle\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@everyone",))

    def test_ownerless_rule_unsets_owners(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octo-cat", "@org/team_name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad-", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# *.py only matches files under /src/, so line 3 shadows it\n"
        "*.py @old-python\n"
        "/src/ @core @org/reviewers\n"
        "docs/ @docs\n"
        "*.rs @rust\n"
        "/tools/ @tools not-a-handle\n"
    )
    FILES = [
        "src/app.py",
        "src/util/helpers.py",
        "docs/index.md",
        "README.md",
        "tools/run.sh",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_resolves_owners_per_path(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": (),
                "docs/index.md": ("@docs",),
                "src/app.py": ("@core", "@org/reviewers"),
                "src/util/helpers.py": ("@core", "@org/reviewers"),
                "tools/run.sh": (),
            },
        )

    def test_detects_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "tools/run.sh"))

    def test_detects_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(OwnerRule(2, "*.py", ("@old-python",)), "shadowed", (3,)),
                DeadRule(OwnerRule(5, "*.rs", ("@rust",)), "unmatched"),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, ((6, "not-a-handle"),))

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@core", 2), ("@docs", 1), ("@org/reviewers", 2)],
        )
        self.assertEqual(self.report.coverage_percent, 60.0)
        reordered = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_coverage_rounds_and_handles_empty_list(self) -> None:
        report = audit_coverage("a/ @a\n", ["a/x", "b/y", "c/z"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
