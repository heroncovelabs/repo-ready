import unittest

from repo_ready.codeowners import audit_codeowners, parse_codeowners, resolve_owners
from repo_ready.codeowners_audit_d27o10c_247 import (
    audit_repository,
    coverage_percent,
    owner_file_counts,
)

CONTENT = (
    "# default owners\n"
    "* @everyone\n"
    "*.py @py-team\n"
    "/src/ @src-team\n"
    "docs/ @docs-team\n"
    "/docs/api.md @api-team\n"
)

FILES = [
    "README.md",
    "app.py",
    "src/main.py",
    "src/lib/util.txt",
    "docs/guide.md",
    "docs/api.md",
    "tools/run.sh",
]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners(CONTENT)
        self.assertEqual(resolve_owners(rules, "docs/api.md"), ("@api-team",))
        self.assertEqual(resolve_owners(rules, "docs/guide.md"), ("@docs-team",))
        self.assertEqual(resolve_owners(rules, "src/main.py"), ("@src-team",))
        self.assertEqual(resolve_owners(rules, "app.py"), ("@py-team",))
        self.assertEqual(resolve_owners(rules, "tools/run.sh"), ("@everyone",))

    def test_later_rule_overrides_earlier_for_same_file(self) -> None:
        content = "*.md @first\n*.md @second\n"
        self.assertEqual(
            resolve_owners(parse_codeowners(content), "a/b.md"), ("@second",)
        )


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("guide.md @g\n")
        self.assertEqual(resolve_owners(rules, "guide.md"), ("@g",))
        self.assertEqual(resolve_owners(rules, "a/b/guide.md"), ("@g",))

    def test_leading_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("/guide.md @g\n")
        self.assertEqual(resolve_owners(rules, "guide.md"), ("@g",))
        self.assertEqual(resolve_owners(rules, "a/guide.md"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("src/app.py @s\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@s",))
        self.assertEqual(resolve_owners(rules, "x/src/app.py"), ())

    def test_directory_pattern_owns_descendants(self) -> None:
        rules = parse_codeowners("docs/ @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "other/docs/a.md"), ("@d",))

    def test_anchored_directory_pattern_only_matches_root(self) -> None:
        rules = parse_codeowners("/docs/ @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "other/docs/a.md"), ())

    def test_glob_star_does_not_cross_slash(self) -> None:
        rules = parse_codeowners("/docs/* @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs/x/a.md"), ())


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        audit = audit_codeowners("*.py @a\n*.py @b\n", ["x.py"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_rule_matching_nothing_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("*.rs @rust\n", ["x.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_is_skipped_when_resolving(self) -> None:
        content = "*.py @good\n*.py not-an-owner\n"
        counts = owner_file_counts(content, ["a.py"])
        self.assertEqual(counts, {"@good": 1})

    def test_invalid_owner_is_reported(self) -> None:
        audit = audit_codeowners("*.py bad owner@\n", ["a.py"])
        self.assertEqual([issue.kind for issue in audit.issues], ["invalid-owner"])


class TestUnownedAndCounts(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))

    def test_rule_without_owners_makes_files_unowned(self) -> None:
        content = "* @all\n/vendor/\n"
        audit = audit_codeowners(content, ["vendor/lib.js", "app.js"])
        self.assertEqual(audit.unowned, ("vendor/lib.js",))
        self.assertEqual(audit.owned, ("app.js",))

    def test_owner_counts_are_deterministic_and_sorted(self) -> None:
        counts = owner_file_counts(CONTENT, FILES)
        self.assertEqual(
            counts,
            {
                "@api-team": 1,
                "@docs-team": 1,
                "@everyone": 2,
                "@py-team": 1,
                "@src-team": 2,
            },
        )
        self.assertEqual(list(counts), sorted(counts))

    def test_multiple_owners_each_count_the_file(self) -> None:
        counts = owner_file_counts("*.py @a dev@example.com\n", ["m.py"])
        self.assertEqual(counts, {"@a": 1, "dev@example.com": 1})

    def test_empty_tracked_paths(self) -> None:
        self.assertEqual(owner_file_counts(CONTENT, []), {})
        self.assertEqual(coverage_percent(audit_codeowners(CONTENT, [])), 100.0)

    def test_duplicate_paths_counted_once(self) -> None:
        counts = owner_file_counts("*.py @a\n", ["a.py", "a.py", "./a.py"])
        self.assertEqual(counts, {"@a": 1})


class TestCoverage(unittest.TestCase):
    def test_coverage_percentage(self) -> None:
        audit = audit_codeowners("*.py @a\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(coverage_percent(audit), 50.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners("*.py @a\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(coverage_percent(audit), 33.33)

    def test_full_coverage(self) -> None:
        audit = audit_codeowners("* @a\n", ["a.py", "b.md"])
        self.assertEqual(coverage_percent(audit), 100.0)

    def test_audit_repository_summary(self) -> None:
        report = audit_repository(CONTENT, FILES)
        self.assertEqual(report.owner_counts, owner_file_counts(CONTENT, FILES))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.audit.unowned, ())
        self.assertTrue(report.audit.ok)

    def test_audit_repository_reports_unowned(self) -> None:
        report = audit_repository("*.py @a\n", ["a.py", "b.md"])
        self.assertEqual(report.audit.unowned, ("b.md",))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertFalse(report.audit.ok)


if __name__ == "__main__":
    unittest.main()
