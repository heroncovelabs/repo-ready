import unittest

from repo_ready.codeowners_audit_d24a6_178 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def _matches(pattern: str, path: str) -> bool:
    return OwnerRule(1, pattern, ("@owner",)).matches(path)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @scribe\ndocs/\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@scribe",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(_matches("\\#notes", "#notes"))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@acme/web-team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-alice", "@acme/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("build", "build/out.txt"))
        self.assertTrue(_matches("build", "pkg/build/out.txt"))
        self.assertTrue(_matches("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(_matches("/build", "build/out.txt"))
        self.assertFalse(_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(_matches("src/app", "src/app/main.py"))
        self.assertFalse(_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_owns_nested_files_only(self) -> None:
        self.assertTrue(_matches("logs/", "logs/a/b.log"))
        self.assertTrue(_matches("logs/", "app/logs/b.log"))
        self.assertFalse(_matches("logs/", "logs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/readme.md"))
        self.assertFalse(_matches("docs/*", "docs/api/readme.md"))
        self.assertTrue(_matches("docs/**/*.md", "docs/a/b/readme.md"))
        self.assertTrue(_matches("**/tests", "pkg/tests/test_x.py"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file10.txt"))
        self.assertFalse(_matches("src/*.py", "src/pkg/mod.py"))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n/src/ @core\n")
        self.assertEqual(effective_owners(rules, "README.md"), ("@default",))
        self.assertEqual(effective_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(effective_owners(rules, "src/main.py"), ("@core",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/src/ @core\n*.py @py\n")
        self.assertEqual(effective_owners(rules, "src/main.py"), ("@py",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py not-a-handle\n")
        self.assertEqual(effective_owners(rules, "app.py"), ("@default",))


class AuditTests(unittest.TestCase):
    CONTENT = (
        "# ownership\n"
        "*.py @py\n"
        "/src/ @core @acme/web\n"
        "/legacy/ @old\n"
        "*.md @docs bogus\n"
        "/docs/ @docs\n"
    )
    FILES = ["src/app.py", "src/util.py", "tools/build.py", "docs/index.md", "Makefile"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(report.coverage_percent, 80.0)

    def test_assignments_are_sorted_and_resolved(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(
            report.assignments,
            {
                "Makefile": (),
                "docs/index.md": ("@docs",),
                "src/app.py": ("@core", "@acme/web"),
                "src/util.py": ("@core", "@acme/web"),
                "tools/build.py": ("@py",),
            },
        )

    def test_per_owner_counts_are_deterministic(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        expected = {"@acme/web": 2, "@core": 2, "@docs": 1, "@py": 1}
        self.assertEqual(report.owner_file_counts, expected)
        self.assertEqual(list(report.owner_file_counts), sorted(expected))
        shuffled = audit_codeowners(self.CONTENT, list(reversed(self.FILES)) + ["./Makefile"])
        self.assertEqual(shuffled, report)

    def test_dead_rules(self) -> None:
        content = "/src/ @core\n*.py @py\n/legacy/ @old\n* @default\n"
        report = audit_codeowners(content, ["src/app.py", "README.md"])
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "/src/", "shadowed", (4,)),
                DeadRule(2, "*.py", "shadowed", (4,)),
                DeadRule(3, "/legacy/", "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_codeowners("*.py @py\n/src/ @core\n", ["src/a.py", "b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "bogus"),))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @default\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
