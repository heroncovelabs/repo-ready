import unittest

from repo_ready.codeowners_audit_d27o9b_197 import (
    DeadRule,
    InvalidHandle,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_handle,
    match_pattern,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing comment\n"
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

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.o"))
        self.assertTrue(match_pattern("build", "src/build/out.o"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b/c.md"))
        self.assertTrue(match_pattern("docs/", "pkg/docs/readme.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("src/*.py", "src/main.py"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/main.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(match_pattern("**/logs", "deep/nested/logs/today.log"))
        self.assertTrue(match_pattern("assets/**", "assets/img/logo.png"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))

    def test_star_matches_every_file(self) -> None:
        self.assertTrue(match_pattern("*", "README.md"))
        self.assertTrue(match_pattern("*", "a/b/c.txt"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_handle_is_ignored(self) -> None:
        content = "* @default\n*.py @py bad!handle\n"
        self.assertEqual(owners_of(content, "main.py"), ("@default",))


class TestHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@alice", "@a-b", "@org/team-x", "dev@example.com"):
            self.assertTrue(is_valid_handle(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_handle(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global fallback is intentionally absent\n"
        "*.py @py\n"
        "/src/ @core\n"
        "/docs/ @docs\n"
        "/scripts/ @ops not-a-handle\n"
        "*.rs @rust\n"
        "src/vendor/\n"
    )
    FILES = [
        "src/app.py",
        "./src/util.py",
        "src/app.py",
        "src/vendor/lib.c",
        "docs/index.md",
        "README.md",
        "scripts/deploy.sh",
        "tools/gen.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            (
                ("README.md", ()),
                ("docs/index.md", ("@docs",)),
                ("scripts/deploy.sh", ()),
                ("src/app.py", ("@core",)),
                ("src/util.py", ("@core",)),
                ("src/vendor/lib.c", ()),
                ("tools/gen.py", ("@py",)),
            ),
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(
            self.report.unowned, ("README.md", "scripts/deploy.sh", "src/vendor/lib.c")
        )

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(6, "*.rs", "unmatched"),),
        )

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @core\n/src/a/ @a\n", ["src/a/x.py", "src/b.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", "shadowed", (2, 3)),))

    def test_invalid_handles(self) -> None:
        self.assertEqual(self.report.invalid_handles, (InvalidHandle(5, "not-a-handle"),))

    def test_owner_counts_are_deterministic(self) -> None:
        report = audit_coverage(
            "* @zed @amy\n/docs/ @bob\n", ["a.txt", "b.txt", "docs/x.md", "docs/y.md"]
        )
        self.assertEqual(report.owner_counts, (("@amy", 2), ("@bob", 2), ("@zed", 2)))
        self.assertEqual(self.report.owner_counts, (("@core", 2), ("@docs", 1), ("@py", 1)))

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.report.coverage_percent, 57.14)
        self.assertEqual(audit_coverage("* @a\n", ["x"]).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["x"]).coverage_percent, 0.0)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
