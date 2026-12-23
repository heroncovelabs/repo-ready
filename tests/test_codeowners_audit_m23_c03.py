import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    CodeownersCoverage,
    coverage_report,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)

PATHS = ["README.md", "src/app.py", "src/util/x.py", "docs/index.md", "docs/a/b.md"]


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\nsrc/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.md @docs  # trailing\n")
        self.assertEqual([r.line for r in rules], [3])
        self.assertEqual(resolve_owners(rules, "a.md"), ("@docs",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(rules, "src/a.c"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("docs/ @docs\n")
        self.assertEqual(resolve_owners(rules, "pkg/docs/a.md"), ("@docs",))

    def test_leading_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "pkg/docs/a.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        rules = parse_codeowners("src/*.py @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "lib/src/app.py"), ())

    def test_single_star_matches_direct_children_only(self) -> None:
        rules = parse_codeowners("docs/* @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/index.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("docs/** @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ("@docs",))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        audit = coverage_report("*.md @a\n* @b\n", ["x.md", "y.md"]).audit
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_partially_overridden_rule_is_not_reported(self) -> None:
        audit = coverage_report("*.md @a\n/src/ @b\n", ["x.md", "src/y.md"]).audit
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported(self) -> None:
        audit = coverage_report("*.md @bad_user!\n", ["x.md"]).audit
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])
        self.assertEqual(audit.unowned, ("x.md",))

    def test_unowned_files_are_listed(self) -> None:
        report = coverage_report("docs/ @docs\n", PATHS)
        self.assertEqual(report.unowned, ("README.md", "src/app.py", "src/util/x.py"))


class TestCounts(unittest.TestCase):
    def test_per_owner_counts_sorted_by_owner(self) -> None:
        content = "* @zeta\n*.md @alpha\ndocs/ @alpha @beta\n"
        self.assertEqual(
            owner_file_counts(content, PATHS),
            (("@alpha", 3), ("@beta", 2), ("@zeta", 2)),
        )

    def test_counts_are_independent_of_input_order_and_duplicates(self) -> None:
        content = "* @a\n"
        forward = owner_file_counts(content, PATHS)
        reverse = owner_file_counts(content, list(reversed(PATHS)) + ["README.md"])
        self.assertEqual(forward, reverse)
        self.assertEqual(forward, (("@a", 5),))

    def test_no_owned_files_gives_empty_counts(self) -> None:
        self.assertEqual(owner_file_counts("", PATHS), ())


class TestCoverage(unittest.TestCase):
    def test_coverage_percentage(self) -> None:
        report = coverage_report("docs/ @docs\n", PATHS)
        self.assertIsInstance(report, CodeownersCoverage)
        self.assertEqual(report.coverage_percent, 40.0)

    def test_coverage_rounded_to_two_decimals(self) -> None:
        report = coverage_report("* @a\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 100.0)
        report = coverage_report("a @a\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        self.assertEqual(coverage_report("* @a\n", []).coverage_percent, 100.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            coverage_report("* @a\n", ["../etc/passwd"])
        with self.assertRaises(ValueError):
            owner_file_counts("* @a\n", ["/abs/path"])


if __name__ == "__main__":
    unittest.main()
