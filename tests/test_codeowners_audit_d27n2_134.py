import unittest

from repo_ready.codeowners_audit_d27n2_134 import (
    CoverageReport,
    InvalidOwner,
    audit_coverage,
    find_invalid_owners,
    normalise_files,
)
from repo_ready.codeowners import parse_codeowners


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        report = audit_coverage(content, ["README.md", "lib/app.js", "web/app.js"])
        self.assertEqual(
            report.resolved,
            (
                ("README.md", ("@default",)),
                ("lib/app.js", ("@js",)),
                ("web/app.js", ("@web",)),
            ),
        )

    def test_earlier_rule_does_not_beat_later_rule(self) -> None:
        report = audit_coverage("/web/ @web\n* @default\n", ["web/app.js"])
        self.assertEqual(report.resolved, (("web/app.js", ("@default",)),))

    def test_rule_without_owners_clears_ownership(self) -> None:
        report = audit_coverage("* @default\n/vendor/\n", ["vendor/lib.c", "src/main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))
        self.assertEqual(report.owned, ("src/main.c",))

    def test_invalid_owner_line_is_skipped_for_resolution(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        report = audit_coverage(content, ["README.md"])
        self.assertEqual(report.resolved, (("README.md", ("@default",)),))


class TestAnchoring(unittest.TestCase):
    def test_leading_slash_anchors_to_root(self) -> None:
        report = audit_coverage("/docs/ @d\n", ["docs/a.md", "x/docs/a.md"])
        self.assertEqual(report.owned, ("docs/a.md",))
        self.assertEqual(report.unowned, ("x/docs/a.md",))

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        report = audit_coverage("docs/ @d\n", ["docs/a.md", "x/docs/a.md"])
        self.assertEqual(report.owned, ("docs/a.md", "x/docs/a.md"))
        self.assertEqual(report.unowned, ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        report = audit_coverage("src/*.py @s\n", ["src/a.py", "pkg/src/a.py"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("pkg/src/a.py",))

    def test_star_does_not_cross_directories(self) -> None:
        report = audit_coverage("/docs/* @d\n", ["docs/a.md", "docs/deep/b.md"])
        self.assertEqual(report.owned, ("docs/a.md",))
        self.assertEqual(report.unowned, ("docs/deep/b.md",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_dead(self) -> None:
        report = audit_coverage("*.py @a\n*.py @b\n", ["a.py", "pkg/b.py"])
        self.assertEqual(report.dead_rules, (1,))
        self.assertEqual(report.resolved[0], ("a.py", ("@b",)))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("docs/ @a\n/docs/x.md @b\n", ["docs/x.md", "docs/y.md"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(
            report.resolved,
            (("docs/x.md", ("@b",)), ("docs/y.md", ("@a",))),
        )

    def test_ownerless_later_rule_shadows_owned_rule(self) -> None:
        report = audit_coverage("/docs/x.md @a\n/docs/ \n", ["docs/x.md"])
        self.assertEqual(report.dead_rules, (1,))
        self.assertEqual(report.resolved, (("docs/x.md", ()),))
        self.assertEqual(report.unowned, ("docs/x.md",))
        self.assertEqual(report.owner_counts, ())

    def test_ownerless_later_rule_leaves_other_files_to_owned_rule(self) -> None:
        report = audit_coverage("* @a\n/docs/ \n", ["docs/x.md", "src/y.py"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(
            report.resolved,
            (("docs/x.md", ()), ("src/y.py", ("@a",))),
        )
        self.assertEqual(report.owner_counts, (("@a", 1),))

    def test_rule_overridden_for_its_only_file_is_dead(self) -> None:
        report = audit_coverage("docs/ @a\n/docs/x.md @b\n", ["docs/x.md"])
        self.assertEqual(report.dead_rules, (1,))

    def test_rule_winning_one_file_is_not_dead(self) -> None:
        report = audit_coverage("*.py @a\n*.md @b\n", ["a.py", "README.md"])
        self.assertEqual(report.dead_rules, ())

    def test_rule_matching_no_files_is_not_dead(self) -> None:
        report = audit_coverage("*.go @go\n* @default\n", ["a.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_rule_is_never_reported_dead(self) -> None:
        report = audit_coverage("*.py @a bad\n* @b\n", ["a.py"])
        self.assertEqual(report.dead_rules, ())


class TestUnowned(unittest.TestCase):
    def test_files_with_no_matching_rule_are_unowned(self) -> None:
        report = audit_coverage("*.py @py\n", ["main.go", "app.py"])
        self.assertEqual(report.unowned, ("main.go",))
        self.assertEqual(report.owned, ("app.py",))

    def test_empty_file_list(self) -> None:
        report = audit_coverage("*.py @py\n", [])
        self.assertEqual(report.total, 0)
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())

    def test_empty_codeowners_leaves_everything_unowned(self) -> None:
        report = audit_coverage("", ["a.py", "b.md"])
        self.assertEqual(report.unowned, ("a.py", "b.md"))
        self.assertEqual(report.coverage_percent, 0.0)


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_owner_counts_are_per_owner_and_sorted(self) -> None:
        content = "* @a @b\n*.py @a\n"
        report = audit_coverage(content, ["x.py", "y.md"])
        self.assertEqual(report.owner_counts, (("@a", 2), ("@b", 1)))
        self.assertEqual(report.count_for("@a"), 2)
        self.assertEqual(report.count_for("@b"), 1)
        self.assertEqual(report.count_for("@nobody"), 0)

    def test_coverage_percent_is_rounded_to_two_decimals(self) -> None:
        report = audit_coverage("*.py @a\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_full_coverage(self) -> None:
        report = audit_coverage("* @a\n", ["a.py", "b.md"])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertIsInstance(report, CoverageReport)

    def test_duplicate_and_unnormalised_paths_count_once(self) -> None:
        report = audit_coverage("* @a\n", ["src\\main.py", "./src/main.py", "src/main.py"])
        self.assertEqual(report.total, 1)
        self.assertEqual(report.resolved, (("src/main.py", ("@a",)),))

    def test_result_is_independent_of_file_order(self) -> None:
        content = "* @a\n*.py @b\n"
        forward = audit_coverage(content, ["a.py", "b.md", "c/d.py"])
        backward = audit_coverage(content, ["c/d.py", "b.md", "a.py"])
        self.assertEqual(forward, backward)


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_owner_is_reported_with_line_and_pattern(self) -> None:
        content = "# header\n*.md @docs not-an-owner\n* @ok\n"
        report = audit_coverage(content, ["README.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.md", "not-an-owner"),),
        )

    def test_valid_user_team_and_email_are_not_reported(self) -> None:
        content = "* @user @org/team dev@example.com\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(report.invalid_owners, ())

    def test_find_invalid_owners_lists_each_bad_token(self) -> None:
        rules = parse_codeowners("a @x bad1 bad2\n")
        self.assertEqual(
            find_invalid_owners(rules),
            (InvalidOwner(1, "a", "bad1"), InvalidOwner(1, "a", "bad2")),
        )


class TestNormaliseFiles(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            normalise_files(["b.py", "a.py", "./b.py"]), ("a.py", "b.py")
        )

    def test_empty_iterable(self) -> None:
        self.assertEqual(normalise_files([]), ())

    def test_bare_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalise_files("a.py")

    def test_non_string_entry_is_rejected(self) -> None:
        for bad in (None, 3, b"a.py"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    normalise_files(["a.py", bad])

    def test_blank_entry_is_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalise_files([bad])

    def test_current_directory_is_not_a_file(self) -> None:
        with self.assertRaises(ValueError):
            normalise_files(["."])

    def test_absolute_and_escaping_paths_are_rejected(self) -> None:
        for bad in ("/etc/passwd", "../outside.py"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalise_files([bad])

    def test_content_must_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage(None, ["a.py"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
