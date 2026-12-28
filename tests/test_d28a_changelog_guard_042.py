import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_042 import (
    RULE_DUPLICATE_UNRELEASED,
    RULE_DUPLICATE_VERSION,
    RULE_INVALID_DATE,
    RULE_INVALID_VERSION,
    RULE_MISSING_UNRELEASED,
    RULE_UNRELEASED_ORDER,
    RULE_VERSION_ORDER,
    RULES,
    ChangelogGuardError,
    Finding,
    GuardReport,
    Release,
    check_changelog,
    parse_releases,
)

VALID = """# Changelog

## [Unreleased]

### Added

- Upcoming.

## [1.2.0] - 2026-01-02

- Shiny.

## [1.1.0] - 2025-12-01

- Fixed.

## [1.0.0] - 2025-01-01

- Initial.
"""


def rules(report: GuardReport) -> list[str]:
    return [f.rule for f in report.findings]


class TestHappyPath(unittest.TestCase):
    def test_valid_changelog_is_ok(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertTrue(report.has_unreleased)
        self.assertEqual(report.findings, ())
        self.assertEqual(
            [r.version for r in report.releases], ["1.2.0", "1.1.0", "1.0.0"]
        )

    def test_release_fields_are_parsed(self) -> None:
        report = check_changelog("## [Unreleased]\n\n## [v2.0.0-rc.1+build.5] - 2026-03-04\n")
        self.assertEqual(
            report.releases,
            (Release(3, "2.0.0-rc.1+build.5", "2026-03-04", (2, 0, 0), ("rc", 1)),),
        )

    def test_parse_releases_returns_document_order(self) -> None:
        releases = parse_releases(VALID)
        self.assertIsInstance(releases, tuple)
        self.assertEqual([r.line for r in releases], [9, 13, 17])
        self.assertEqual(releases[0].core, (1, 2, 0))
        self.assertIsNone(releases[0].prerelease)

    def test_report_and_finding_are_frozen(self) -> None:
        report = check_changelog("## [1.0.0] - 2025-01-01\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.ok = False  # type: ignore[misc]
        self.assertEqual(len(report.findings), 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings[0].rule = "x"  # type: ignore[misc]

    def test_headings_inside_fenced_code_are_ignored(self) -> None:
        text = "## [Unreleased]\n\n```md\n## [9.9.9] - 2099-01-01\n```\n\n## [1.0.0] - 2025-01-01\n"
        self.assertEqual([r.version for r in check_changelog(text).releases], ["1.0.0"])

    def test_tilde_fence_is_ignored(self) -> None:
        text = "## [Unreleased]\n~~~\n## [1.0.0] - 2025-01-01\n~~~\n"
        self.assertEqual(check_changelog(text).releases, ())

    def test_non_release_level_two_headings_are_ignored(self) -> None:
        text = "## [Unreleased]\n\n## About\n\n## [1.0.0] - 2025-01-01\n"
        report = check_changelog(text)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.releases), 1)

    def test_bare_unreleased_heading_is_accepted(self) -> None:
        self.assertTrue(check_changelog("## Unreleased\n").has_unreleased)

    def test_bom_is_stripped(self) -> None:
        self.assertTrue(check_changelog("\ufeff## [Unreleased]\n").ok)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_document_reports_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertFalse(report.has_unreleased)
        self.assertEqual(report.releases, ())
        self.assertEqual(rules(report), [RULE_MISSING_UNRELEASED])
        self.assertEqual(report.findings[0].line, 0)

    def test_whitespace_only_document(self) -> None:
        self.assertEqual(rules(check_changelog("\n  \n\t\n")), [RULE_MISSING_UNRELEASED])

    def test_unreleased_only_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_single_release_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n## [0.0.0] - 2025-01-01\n").ok)

    def test_zero_and_large_components_are_valid(self) -> None:
        text = "## [Unreleased]\n## [10.0.0] - 2025-01-01\n## [9.99.100] - 2025-01-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_leading_zero_component_is_invalid(self) -> None:
        text = "## [Unreleased]\n## [01.0.0] - 2025-01-01\n"
        self.assertEqual(rules(check_changelog(text)), [RULE_INVALID_VERSION])

    def test_leap_day_is_valid_and_non_leap_day_is_invalid(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n## [1.0.0] - 2024-02-29\n").ok)
        self.assertEqual(
            rules(check_changelog("## [Unreleased]\n## [1.0.0] - 2023-02-29\n")),
            [RULE_INVALID_DATE],
        )

    def test_prerelease_orders_below_release(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## [1.0.0-rc.1] - 2025-01-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_build_metadata_is_ignored_for_duplicates(self) -> None:
        text = "## [Unreleased]\n## [1.0.0+a] - 2025-01-01\n## [1.0.0+b] - 2025-01-01\n"
        self.assertEqual(rules(check_changelog(text)), [RULE_DUPLICATE_VERSION])


class TestUnreleased(unittest.TestCase):
    def test_missing_unreleased_is_reported(self) -> None:
        report = check_changelog("## [1.0.0] - 2025-01-01\n")
        self.assertFalse(report.has_unreleased)
        self.assertIn(RULE_MISSING_UNRELEASED, rules(report))

    def test_duplicate_unreleased_is_reported_on_later_line(self) -> None:
        text = "## [Unreleased]\n\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_DUPLICATE_UNRELEASED])
        self.assertEqual(report.findings[0].line, 3)

    def test_unreleased_after_release_is_reported(self) -> None:
        text = "## [1.0.0] - 2025-01-01\n\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_UNRELEASED_ORDER])
        self.assertEqual(report.findings[0].line, 3)

    def test_unreleased_inside_code_block_is_not_counted(self) -> None:
        text = "```\n## [Unreleased]\n```\n## [1.0.0] - 2025-01-01\n"
        self.assertEqual(rules(check_changelog(text)), [RULE_MISSING_UNRELEASED])


class TestVersionValidation(unittest.TestCase):
    def test_invalid_version_is_reported(self) -> None:
        text = "## [Unreleased]\n## [1.0] - 2025-01-01\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_INVALID_VERSION])
        self.assertEqual(report.findings[0].line, 2)
        self.assertEqual(report.releases, ())

    def test_invalid_version_is_excluded_from_ordering(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## [1.x.0] - 2025-01-01\n## [2.0.0] - 2025-01-01\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_INVALID_VERSION, RULE_VERSION_ORDER])

    def test_v_prefix_is_accepted_and_normalized(self) -> None:
        releases = parse_releases("## [Unreleased]\n## v1.0.0 - 2025-01-01\n")
        self.assertEqual(releases[0].version, "1.0.0")

    def test_unbracketed_version_is_accepted(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n## 1.0.0 - 2025-01-01\n").ok)

    def test_invalid_prerelease_identifier_is_reported(self) -> None:
        text = "## [Unreleased]\n## [1.0.0-01] - 2025-01-01\n"
        self.assertEqual(rules(check_changelog(text)), [RULE_INVALID_VERSION])


class TestDates(unittest.TestCase):
    def test_missing_date_is_reported(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n")
        self.assertEqual(rules(report), [RULE_INVALID_DATE])
        self.assertIsNone(report.releases[0].date)

    def test_non_iso_date_is_reported(self) -> None:
        self.assertEqual(
            rules(check_changelog("## [Unreleased]\n## [1.0.0] - 01/02/2025\n")),
            [RULE_INVALID_DATE],
        )

    def test_impossible_calendar_date_is_reported(self) -> None:
        self.assertEqual(
            rules(check_changelog("## [Unreleased]\n## [1.0.0] - 2025-13-01\n")),
            [RULE_INVALID_DATE],
        )

    def test_date_without_dash_separator_is_reported(self) -> None:
        self.assertEqual(
            rules(check_changelog("## [Unreleased]\n## [1.0.0] 2025-01-01\n")),
            [RULE_INVALID_DATE],
        )


class TestDuplicates(unittest.TestCase):
    def test_duplicate_version_points_to_first_occurrence(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## [1.0.0] - 2025-01-02\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_DUPLICATE_VERSION])
        self.assertEqual(report.findings[0].line, 3)
        self.assertIn("first on line 2", report.findings[0].message)

    def test_v_prefix_duplicate_is_detected(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## v1.0.0 - 2025-01-01\n"
        self.assertEqual(rules(check_changelog(text)), [RULE_DUPLICATE_VERSION])


class TestOrdering(unittest.TestCase):
    def test_ascending_order_is_reported(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## [1.1.0] - 2025-02-01\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_VERSION_ORDER])
        self.assertEqual(report.findings[0].line, 3)

    def test_patch_and_minor_precedence(self) -> None:
        text = "## [Unreleased]\n## [1.0.10] - 2025-01-01\n## [1.0.9] - 2025-01-01\n"
        self.assertTrue(check_changelog(text).ok)
        text = "## [Unreleased]\n## [1.0.9] - 2025-01-01\n## [1.0.10] - 2025-01-01\n"
        self.assertEqual(rules(check_changelog(text)), [RULE_VERSION_ORDER])

    def test_numeric_prerelease_identifiers_compare_numerically(self) -> None:
        text = "## [Unreleased]\n## [1.0.0-rc.10] - 2025-01-01\n## [1.0.0-rc.2] - 2025-01-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_numeric_identifier_sorts_below_alphanumeric(self) -> None:
        text = "## [Unreleased]\n## [1.0.0-alpha] - 2025-01-01\n## [1.0.0-1] - 2025-01-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_longer_prerelease_sorts_above_prefix(self) -> None:
        text = "## [Unreleased]\n## [1.0.0-alpha.1] - 2025-01-01\n## [1.0.0-alpha] - 2025-01-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_single_ascending_step_is_one_finding(self) -> None:
        text = (
            "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## [3.0.0] - 2025-01-01\n"
            "## [2.0.0] - 2025-01-01\n"
        )
        report = check_changelog(text)
        self.assertEqual(rules(report), [RULE_VERSION_ORDER])
        self.assertEqual(report.findings[0].line, 3)

    def test_every_ascending_step_is_reported(self) -> None:
        text = (
            "## [Unreleased]\n## [1.0.0] - 2025-01-01\n## [2.0.0] - 2025-01-01\n"
            "## [3.0.0] - 2025-01-01\n"
        )
        report = check_changelog(text)
        self.assertEqual([f.line for f in report.findings], [3, 4])


class TestDeterminism(unittest.TestCase):
    def test_findings_are_sorted_by_line_then_rule(self) -> None:
        text = (
            "## [1.0.0] - 2025-01-01\n"
            "## [Unreleased]\n"
            "## [1.0.0] 2025-01-01\n"
            "## [1.0] - bad\n"
        )
        report = check_changelog(text)
        keys = [(f.line, RULES.index(f.rule)) for f in report.findings]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            rules(report),
            [
                RULE_UNRELEASED_ORDER,
                RULE_INVALID_DATE,
                RULE_DUPLICATE_VERSION,
                RULE_INVALID_VERSION,
            ],
        )

    def test_repeated_runs_are_identical(self) -> None:
        text = "## [1.0.0] - x\n## [1.0.0] - 2025-01-01\n## [0.1.0]\n"
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_rules_tuple_is_fixed(self) -> None:
        self.assertEqual(
            RULES,
            (
                RULE_MISSING_UNRELEASED,
                RULE_DUPLICATE_UNRELEASED,
                RULE_UNRELEASED_ORDER,
                RULE_INVALID_VERSION,
                RULE_INVALID_DATE,
                RULE_DUPLICATE_VERSION,
                RULE_VERSION_ORDER,
            ),
        )


class TestInputValidation(unittest.TestCase):
    def test_check_rejects_non_string(self) -> None:
        for bad in (None, b"## [Unreleased]", 1, ["## [Unreleased]"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError) as ctx:
                check_changelog(bad)  # type: ignore[arg-type]
            self.assertIn("markdown_text must be a str", str(ctx.exception))

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            parse_releases(None)  # type: ignore[arg-type]
        self.assertIn("markdown_text must be a str", str(ctx.exception))

    def test_guard_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ChangelogGuardError, ValueError))

    def test_finding_is_value_object(self) -> None:
        self.assertEqual(Finding("x", 1, "m"), Finding("x", 1, "m"))


if __name__ == "__main__":
    unittest.main()
