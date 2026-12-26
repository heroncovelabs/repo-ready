import unittest

from repo_ready.codeowners_audit_d26o7c_009 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_rules,
    resolve_owners,
)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_rules(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_rules("/vendor/\n"), (OwnerRule(1, "/vendor/", ()),))


class TestMatching(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        return OwnerRule(1, pattern, ("@a",)).matches(path)

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertFalse(OwnerRule(1, "docs", ()).anchored)
        self.assertTrue(self.match("docs", "docs/index.md"))
        self.assertTrue(self.match("docs", "src/docs/index.md"))
        self.assertTrue(self.match("*.md", "a/b/README.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(OwnerRule(1, "/docs", ()).anchored)
        self.assertTrue(self.match("/docs", "docs/index.md"))
        self.assertFalse(self.match("/docs", "src/docs/index.md"))
        self.assertTrue(self.match("src/docs", "src/docs/index.md"))
        self.assertFalse(self.match("src/docs", "lib/src/docs/index.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(self.match("build/", "build/out/app.js"))
        self.assertFalse(self.match("build/", "build"))
        self.assertFalse(self.match("build/", "builder/app.js"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(self.match("docs/*", "docs/a.md"))
        self.assertFalse(self.match("docs/*", "docs/sub/a.md"))
        self.assertTrue(self.match("docs/**", "docs/sub/a.md"))
        self.assertTrue(self.match("**/logs", "deep/nested/logs/x.log"))
        self.assertTrue(self.match("file?.txt", "file1.txt"))
        self.assertFalse(self.match("file?.txt", "file10.txt"))
        self.assertTrue(self.match("*", "any/path.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@bad-", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_rules("* @default\n*.js @js\n/web/ @web\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        self.assertEqual(resolve_owners(rules, "lib/app.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "web/app.js"), ("@web",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_rules("/web/ @web\n*.js @js\n")
        self.assertEqual(resolve_owners(rules, "web/app.js"), ("@js",))

    def test_later_ownerless_rule_unowns_paths(self) -> None:
        rules = parse_rules("* @default\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_rules("* @default\n*.py @ok not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "main.py"), ("@default",))


class TestAuditCoverage(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "# owners",
            "*.md @docs",
            "/src/ @core @org/backend",
            "/src/legacy/ @old",
            "/src/ @core",
            "*.rs @rust",
            "/tools/ @tools nope",
        ]
    )
    PATHS = [
        "src/app.py",
        "README.md",
        "src/legacy/old.py",
        "scripts/run.sh",
        "tools/gen.py",
        "docs/guide.md",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": ("@docs",),
                "docs/guide.md": ("@docs",),
                "scripts/run.sh": (),
                "src/app.py": ("@core",),
                "src/legacy/old.py": ("@core",),
                "tools/gen.py": (),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/run.sh", "tools/gen.py"))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(3, "/src/", "shadowed", (5,)),
                DeadRule(4, "/src/legacy/", "shadowed", (5,)),
                DeadRule(6, "*.rs", "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "nope"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, (("@core", 2), ("@docs", 2)))
        self.assertEqual(self.report.total, 6)
        self.assertEqual(self.report.owned, 4)
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.PATHS)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# empty\n", ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
