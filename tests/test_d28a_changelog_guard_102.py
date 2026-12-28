"""Unit tests for repo_ready.d28a_changelog_guard_102."""

from __future__ import annotations

import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_102 import (
    ChangelogFinding,
    ChangelogGuardError,
    ChangelogGuardReport,
    ChangelogHeading,
    SemVer,
    guard_changelog,
    parse_headings,
    parse_semver,
)

GOOD = """# Changelog

## [Unreleased]

## [1.2.0] - 2024-03-01

## [1.1.0] - 2024-02-01

## [1.0.0] - 2024-01-01
"""


def rules(report: ChangelogGuardReport) -> list[str]:
    return [f.rule for f in report.findings]


class ParseSemverTests(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(parse_semver("v0.0.1"), SemVer(0, 0, 1))

    def test_prerelease_and_build_are_kept(self) -> None:
        version = parse_semver("2.0.0-rc.1+build.5")
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "5"))
        self.assertEqual(str(version), "2.0.0-rc.1+build.5")

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "invalid semantic version"):
            parse_semver("01.2.3")

    def test_rejects_missing_patch(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            parse_semver("1.2")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            parse_semver("")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "version must be str"):
            parse_semver(123)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ChangelogGuardError, ValueError))


class PrecedenceTests(unittest.TestCase):
    def assertOrder(self, lower: str, higher: str) -> None:
        self.assertEqual(parse_semver(lower).compare(parse_semver(higher)), -1)
        self.assertEqual(parse_semver(higher).compare(parse_semver(lower)), 1)

    def test_numeric_components_compare_as_integers(self) -> None:
        self.assertOrder("1.9.0", "1.10.0")

    def test_patch_and_minor_ordering(self) -> None:
        self.assertOrder("1.0.9", "1.1.0")
        self.assertOrder("1.9.9", "2.0.0")

    def test_prerelease_sorts_below_release(self) -> None:
        self.assertOrder("1.0.0-rc.1", "1.0.0")

    def test_numeric_prerelease_identifiers_sort_before_alphanumeric(self) -> None:
        self.assertOrder("1.0.0-1", "1.0.0-alpha")

    def test_numeric_prerelease_identifiers_compare_as_integers(self) -> None:
        self.assertOrder("1.0.0-alpha.2", "1.0.0-alpha.10")

    def test_longer_prerelease_sorts_above_prefix(self) -> None:
        self.assertOrder("1.0.0-alpha", "1.0.0-alpha.1")

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(parse_semver("1.0.0+a").compare(parse_semver("1.0.0+b")), 0)

    def test_compare_rejects_non_semver(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver("1.0.0").compare("1.0.0")  # type: ignore[arg-type]


class ParseHeadingsTests(unittest.TestCase):
    def test_empty_text_yields_no_headings(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_non_string_text_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "changelog text must be str"):
            parse_headings(None)  # type: ignore[arg-type]

    def test_unreleased_and_release_headings_in_order(self) -> None:
        headings = parse_headings(GOOD)
        self.assertEqual([h.kind for h in headings], ["unreleased", "release", "release", "release"])
        self.assertEqual(headings[1].line, 5)
        self.assertEqual(headings[1].version, SemVer(1, 2, 0))
        self.assertIsNone(headings[1].error)

    def test_unreleased_heading_has_no_version(self) -> None:
        heading = parse_headings("## [Unreleased]\n")[0]
        self.assertEqual(heading, ChangelogHeading(1, "unreleased", "[Unreleased]"))

    def test_unreleased_is_case_insensitive_and_unbracketed(self) -> None:
        headings = parse_headings("## unreleased\n## UNRELEASED - 2024-01-01\n")
        self.assertEqual([h.kind for h in headings], ["unreleased", "unreleased"])

    def test_level_three_and_level_one_headings_are_ignored(self) -> None:
        text = "# [1.0.0]\n### [2.0.0]\n## [3.0.0]\n"
        self.assertEqual([h.line for h in parse_headings(text)], [3])

    def test_non_release_level_two_headings_are_ignored(self) -> None:
        self.assertEqual(parse_headings("## About\n## Added\n"), ())

    def test_headings_inside_fenced_code_are_ignored(self) -> None:
        text = "```md\n## [9.9.9]\n```\n## [1.0.0]\n"
        self.assertEqual([h.version for h in parse_headings(text)], [SemVer(1, 0, 0)])

    def test_tilde_fence_is_ignored(self) -> None:
        text = "~~~\n## [9.9.9]\n~~~\n## [1.0.0]\n"
        self.assertEqual(len(parse_headings(text)), 1)

    def test_closing_fence_must_match_marker(self) -> None:
        text = "````\n```\n## [9.9.9]\n````\n## [1.0.0]\n"
        self.assertEqual([h.version for h in parse_headings(text)], [SemVer(1, 0, 0)])

    def test_malformed_version_heading_is_recorded_with_error(self) -> None:
        heading = parse_headings("## [1.x.0]\n")[0]
        self.assertEqual(heading.kind, "release")
        self.assertIsNone(heading.version)
        self.assertIn("invalid semantic version", heading.error or "")

    def test_closing_hashes_are_stripped(self) -> None:
        heading = parse_headings("## [1.0.0] ##\n")[0]
        self.assertEqual(heading.version, SemVer(1, 0, 0))

    def test_crlf_line_endings(self) -> None:
        headings = parse_headings("## [Unreleased]\r\n## [1.0.0]\r\n")
        self.assertEqual([h.line for h in headings], [1, 2])

    def test_heading_dataclasses_are_frozen(self) -> None:
        heading = parse_headings("## [1.0.0]\n")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            heading.line = 9  # type: ignore[misc]


class GuardHappyPathTests(unittest.TestCase):
    def test_well_formed_changelog_is_ok(self) -> None:
        report = guard_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_report_contains_parsed_headings(self) -> None:
        report = guard_changelog(GOOD)
        self.assertEqual(len(report.headings), 4)

    def test_prerelease_between_releases_is_ordered(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [2.0.0-rc.1]\n## [1.0.0]\n"
        self.assertTrue(guard_changelog(text).ok)

    def test_repeated_guard_calls_are_deterministic(self) -> None:
        bad = "## [1.0.0]\n## [2.0.0]\n## [2.0.0]\n"
        self.assertEqual(guard_changelog(bad), guard_changelog(bad))


class GuardEmptyAndBoundaryTests(unittest.TestCase):
    def test_empty_document_reports_missing_unreleased(self) -> None:
        report = guard_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(rules(report), ["missing-unreleased"])
        self.assertEqual(report.findings[0].line, 0)

    def test_document_with_only_unreleased_is_ok(self) -> None:
        self.assertTrue(guard_changelog("## [Unreleased]\n").ok)

    def test_single_release_without_unreleased_reports_missing(self) -> None:
        self.assertEqual(rules(guard_changelog("## [1.0.0]\n")), ["missing-unreleased"])

    def test_zero_version_is_valid_boundary(self) -> None:
        self.assertTrue(guard_changelog("## [Unreleased]\n## [0.0.1]\n## [0.0.0]\n").ok)

    def test_non_string_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            guard_changelog(b"## [Unreleased]\n")  # type: ignore[arg-type]


class GuardUnreleasedTests(unittest.TestCase):
    def test_missing_unreleased_is_reported(self) -> None:
        report = guard_changelog("## [1.0.0]\n")
        self.assertEqual(report.findings[0].rule, "missing-unreleased")

    def test_duplicate_unreleased_is_reported_at_second_line(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [Unreleased]\n")
        self.assertEqual(rules(report), ["duplicate-unreleased"])
        self.assertEqual(report.findings[0].line, 2)

    def test_unreleased_after_release_is_reported(self) -> None:
        report = guard_changelog("## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(rules(report), ["unreleased-not-first"])
        self.assertEqual(report.findings[0].line, 2)

    def test_unreleased_must_precede_first_release_only(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(rules(report), ["duplicate-unreleased"])


class GuardSemverOrderTests(unittest.TestCase):
    def test_ascending_order_is_reported(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0]\n## [2.0.0]\n")
        self.assertEqual(rules(report), ["semver-order"])
        self.assertEqual(report.findings[0].line, 3)

    def test_out_of_order_minor_is_reported(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.2.0]\n## [1.10.0]\n## [1.3.0]\n")
        self.assertEqual(rules(report), ["semver-order"])
        self.assertEqual(report.findings[0].line, 3)

    def test_each_out_of_order_release_is_reported(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0]\n## [2.0.0]\n## [3.0.0]\n")
        self.assertEqual([f.line for f in report.findings], [3, 4])

    def test_release_sorting_above_prerelease_is_reported(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n")
        self.assertEqual(rules(report), ["semver-order"])

    def test_order_message_names_both_versions(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0]\n## [2.0.0]\n")
        message = report.findings[0].message
        self.assertIn("2.0.0", message)
        self.assertIn("1.0.0", message)


class GuardDuplicateTests(unittest.TestCase):
    def test_duplicate_version_reported_at_later_line(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(rules(report), ["duplicate-version"])
        self.assertEqual(report.findings[0].line, 3)
        self.assertIn("line 2", report.findings[0].message)

    def test_duplicate_detected_through_v_prefix(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [v1.0.0]\n## [1.0.0]\n")
        self.assertEqual(rules(report), ["duplicate-version"])

    def test_build_metadata_difference_is_duplicate(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n")
        self.assertEqual(rules(report), ["duplicate-version"])

    def test_duplicate_is_not_also_reported_as_order_error(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertNotIn("semver-order", rules(report))


class GuardMalformedTests(unittest.TestCase):
    def test_invalid_semver_heading_is_reported(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [1.0]\n")
        self.assertEqual(rules(report), ["invalid-semver"])
        self.assertEqual(report.findings[0].line, 2)

    def test_invalid_semver_does_not_break_ordering_of_others(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [2.0.0]\n## [1.x.0]\n## [1.0.0]\n")
        self.assertEqual(rules(report), ["invalid-semver"])

    def test_invalid_semver_is_not_compared_against_neighbours(self) -> None:
        report = guard_changelog("## [Unreleased]\n## [3.0.0]\n## [01.0.0]\n## [2.0.0]\n")
        self.assertEqual(rules(report), ["invalid-semver"])

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## [1.0.0]\n## [1.0]\n"
        report = guard_changelog(text)
        ordered = sorted(report.findings, key=lambda f: (f.line, f.rule, f.message))
        self.assertEqual(list(report.findings), ordered)
        self.assertEqual([f.line for f in report.findings], [2, 3, 4])

    def test_findings_are_frozen(self) -> None:
        finding = ChangelogFinding("missing-unreleased", 0, "x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.line = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
