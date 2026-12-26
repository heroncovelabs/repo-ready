import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d26o8b_133 import (
    audit_codeowners,
    build_coverage_report,
    coverage_percent,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_never_overrides_later_one(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_comments_do_not_affect_precedence(self) -> None:
        content = "# header\n* @a\n# note\n*.py @b # python\n"
        self.assertEqual(owners_of(content, "m.py"), ("@b",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "*.py @py\n"
        self.assertEqual(owners_of(content, "a.py"), ("@py",))
        self.assertEqual(owners_of(content, "pkg/sub/a.py"), ("@py",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/guide.md"), ())

    def test_interior_slash_anchors_pattern(self) -> None:
        content = "src/*.py @src\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@src",))
        self.assertEqual(owners_of(content, "lib/src/a.py"), ())
        self.assertEqual(owners_of(content, "src/deep/a.py"), ())

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(owners_of(content, "a/docs/x.md"), ("@docs",))

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        content = "/lib/ @lib\n"
        self.assertEqual(owners_of(content, "lib/a/b/c.txt"), ("@lib",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        content = "*.py @first\n*.py @second\n"
        audit = audit_codeowners(content, ["a.py", "pkg/b.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])
        self.assertIn("overridden by line(s) 2", audit.issues[0].message)

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        content = "* @default\n/docs/ @docs\n"
        audit = audit_codeowners(content, ["docs/a.md", "README.md"])
        self.assertEqual(audit.issues, ())

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        content = "*.rs @rust\n"
        audit = audit_codeowners(content, ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_is_reported_and_skipped(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        audit = audit_codeowners(content, ["README.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestUnowned(unittest.TestCase):
    def test_rule_without_owners_leaves_paths_unowned(self) -> None:
        content = "* @default\n/vendor/\n"
        audit = audit_codeowners(content, ["vendor/lib.c", "src/main.c"])
        self.assertEqual(audit.unowned, ("vendor/lib.c",))
        self.assertEqual(audit.owned, ("src/main.c",))

    def test_path_with_no_matching_rule_is_unowned(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["main.go"])
        self.assertEqual(audit.unowned, ("main.go",))
        self.assertFalse(audit.ok)

    def test_paths_are_deduplicated_and_sorted(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["b.py", "a.go", "b.py", "a.go"])
        self.assertEqual(audit.owned, ("b.py",))
        self.assertEqual(audit.unowned, ("a.go",))
        self.assertEqual(audit.total, 2)


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_multi_owner_aware(self) -> None:
        content = "* @a @b\n*.py @a\n"
        audit = audit_codeowners(content, ["x.py", "README.md", "z.txt"])
        self.assertEqual(owner_file_counts(audit), (("@a", 3), ("@b", 2)))

    def test_coverage_percent_is_exact(self) -> None:
        audit = audit_codeowners("*.py @py\n", ["a.py", "b.py", "c.go"])
        self.assertEqual(coverage_percent(audit), Fraction(200, 3))

    def test_empty_repository_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @a\n", [])
        self.assertEqual(coverage_percent(audit), Fraction(100))
        self.assertTrue(audit.ok)

    def test_report_is_deterministic_regardless_of_input_order(self) -> None:
        content = "* @a\n*.py @b\n/vendor/\n"
        paths = ["vendor/x.c", "b.py", "a.md", "c.py"]
        first = build_coverage_report(content, paths)
        second = build_coverage_report(content, list(reversed(paths)))
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, (("@a", 1), ("@b", 2)))
        self.assertEqual(first.unowned, ("vendor/x.c",))
        self.assertEqual(first.total, 4)
        self.assertEqual(first.percent, Fraction(300, 4))
        self.assertFalse(first.ok)

    def test_report_ok_when_fully_owned_and_no_issues(self) -> None:
        report = build_coverage_report("* @a\n", ["a.py"])
        self.assertTrue(report.ok)
        self.assertEqual(report.percent, Fraction(100))


if __name__ == "__main__":
    unittest.main()
