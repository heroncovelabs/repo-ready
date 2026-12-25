import unittest

from repo_ready.codeowners_audit_d24e1_151 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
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
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/static/app.js"))
        self.assertTrue(match_pattern("build", "pkg/build/out.bin"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.bin"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.bin"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        self.assertTrue(match_pattern("apps/", "apps/web/main.py"))
        self.assertTrue(match_pattern("apps/", "lib/apps/x.py"))
        self.assertFalse(match_pattern("apps/", "apps"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/setup.md"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/today.txt"))
        self.assertTrue(match_pattern("src/**", "src/a/b/c.py"))
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertFalse(match_pattern("*.py", "script.pyc"))


class TestResolve(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @python\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @python\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @python not-a-handle\n"
        self.assertEqual(owners_of(content, "main.py"), ("@everyone",))


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @core\n*.md @docs @core\n")
        report = audit_coverage(
            rules, ["src/a.py", "./README.md", "scripts/run.sh", "Makefile", "src/a.py"]
        )
        self.assertEqual(
            report.owners_by_path,
            {
                "Makefile": (),
                "README.md": ("@docs", "@core"),
                "scripts/run.sh": (),
                "src/a.py": ("@core",),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "scripts/run.sh"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_owner_file_counts_are_sorted_and_deterministic(self) -> None:
        rules = parse_codeowners("* @zed\n*.py @alpha @zed\n")
        paths = ["b.py", "a.txt", "c.py"]
        report = audit_coverage(rules, paths)
        self.assertEqual(list(report.owner_file_counts.items()), [("@alpha", 2), ("@zed", 3)])
        self.assertEqual(audit_coverage(rules, reversed(paths)), report)

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        rules = parse_codeowners("*.py @old\n/docs/ @writers\n* @everyone\n/src/ @core\n")
        report = audit_coverage(rules, ["src/a.py", "tool.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (3, 4)),
                DeadRule(rules[1], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        rules = parse_codeowners("*.py @python\n/src/ @core\n")
        report = audit_coverage(rules, ["src/a.py", "tool.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles_reported(self) -> None:
        rules = parse_codeowners("* @ok bad-handle\n*.py @-nope dev@example.com\n")
        report = audit_coverage(rules, ["x.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "@-nope")),
        )
        self.assertEqual(report.unowned, ("x.py",))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
