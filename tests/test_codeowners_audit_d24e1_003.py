import unittest

from repo_ready.codeowners_audit_d24e1_003 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team # inline comment\n\\#notes @doc\n/docs/ @org/docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@doc",)),
                OwnerRule(5, "/docs/", ("@org/docs",)),
            ),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/"), (OwnerRule(1, "vendor/", ()),))


class MatchTests(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.o"))
        self.assertTrue(match_pattern("build", "pkg/build/out.o"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.o"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_matches_descendants_only(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_single_star_segment_matches_direct_children(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(match_pattern("lib/**", "lib/x/y.c"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertFalse(match_pattern("src/*.py", "src/pkg/a.py"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.js @js\n/web/ @web\n")
        self.assertEqual(resolve_owners(rules, "web/app.js"), ("@web",))
        self.assertEqual(resolve_owners(rules, "lib/app.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "README"), ("@default",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/web/ @web\n*.js @js\n* @default\n")
        self.assertEqual(resolve_owners(rules, "web/app.js"), ("@default",))

    def test_later_rule_without_owners_unowns(self) -> None:
        rules = parse_codeowners("* @default\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class OwnerHandleTests(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@bad-", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class AuditTests(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage("/src/ @core\n*.md @docs\n", ["src/a.py", "README.md", "setup.cfg"])
        self.assertEqual(report.unowned, ("setup.cfg",))
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(report.owners_by_path["README.md"], ("@docs",))

    def test_per_owner_counts_are_sorted_and_deduplicated(self) -> None:
        report = audit_coverage(
            "* @zed\n/src/ @core @alpha\n",
            ["src/b.py", "src/a.py", "src/a.py", "Makefile"],
        )
        self.assertEqual(list(report.owner_file_counts.items()), [("@alpha", 2), ("@core", 2), ("@zed", 1)])
        self.assertEqual(list(report.owners_by_path), ["Makefile", "src/a.py", "src/b.py"])
        self.assertEqual(report.coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.py @py\n/src/ @core\n/missing/ @ghost\n"
        report = audit_coverage(content, ["src/a.py", "src/b.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed", (2,)), DeadRule(rules[2], "unmatched")),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @core\n", ["src/a.py", "tool.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_reported_and_dropped(self) -> None:
        report = audit_coverage("* @ok not-a-handle\n/docs/ @@bad\n", ["docs/a.md", "x.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "not-a-handle"), InvalidOwner(2, "@@bad")),
        )
        self.assertEqual(report.owners_by_path["x.py"], ("@ok",))
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
