import datetime as dt
import unittest

from repo_ready.d28a_changelog_guard_022 import (
    ChangelogFinding,
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogReport,
    check_changelog,
    compare_versions,
    parse_changelog,
)

GOOD = """# Changelog

## [Unreleased]

## [1.2.0] - 2024-02-01
### Added
- thing

## [1.1.0] - 2024-01-01

## [1.0.0] - 2023-12-01
"""


def rules(text: str) -> list[str]:
    return [f.rule for f in check_changelog(text).findings]


class TestParseHappy(unittest.TestCase):
    def test_parses_release_and_unreleased_headings_in_order(self) -> None:
        headings = parse_changelog(GOOD)
        self.assertEqual([h.line for h in headings], [3, 5, 9, 11])
        self.assertTrue(headings[0].unreleased)
        self.assertIsNone(headings[0].version)
        self.assertEqual(headings[1].version, "1.2.0")
        self.assertEqual(headings[1].date, dt.date(2024, 2, 1))
        self.assertEqual(headings[1].precedence, (1, 2, 0, None))

    def test_heading_is_frozen_dataclass(self) -> None:
        heading = parse_changelog(GOOD)[1]
        self.assertIsInstance(heading, ChangelogHeading)
        with self.assertRaises(Exception):
            heading.version = "9.9.9"  # type: ignore[misc]

    def test_heading_without_date_or_brackets(self) -> None:
        headings = parse_changelog("## 1.0.0\n")
        self.assertEqual(headings[0].version, "1.0.0")
        self.assertIsNone(headings[0].date)
        self.assertIsNone(headings[0].raw_date)

    def test_prerelease_precedence_is_parsed(self) -> None:
        heading = parse_changelog("## [2.0.0-rc.1+build.5] - 2024-01-01\n")[0]
        self.assertEqual(heading.precedence, (2, 0, 0, ("rc", 1)))

    def test_unreleased_is_case_insensitive_and_unbracketed(self) -> None:
        headings = parse_changelog("## unreleased\n")
        self.assertEqual(len(headings), 1)
        self.assertTrue(headings[0].unreleased)

    def test_clean_document_is_ok(self) -> None:
        report = check_changelog(GOOD)
        self.assertIsInstance(report, ChangelogReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.headings), 4)

    def test_fenced_code_headings_are_ignored(self) -> None:
        text = "## [Unreleased]\n```md\n## [9.9.9] - 2024-01-01\n```\n## [1.0.0]\n"
        self.assertEqual([h.version for h in parse_changelog(text)[1:]], ["1.0.0"])

    def test_tilde_fence_with_longer_closing_fence(self) -> None:
        text = "~~~~\n## [9.9.9]\n~~~~~\n## [Unreleased]\n"
        self.assertEqual(len(parse_changelog(text)), 1)

    def test_non_release_level_2_headings_are_ignored(self) -> None:
        text = "## About\n## Added\n### [5.0.0]\n## [Unreleased]\n"
        self.assertEqual(len(parse_changelog(text)), 1)

    def test_crlf_line_endings(self) -> None:
        text = "## [Unreleased]\r\n## [1.0.0]\r\n"
        self.assertEqual([h.line for h in parse_changelog(text)], [1, 2])

    def test_compare_versions_precedence(self) -> None:
        self.assertEqual(compare_versions("1.2.3", "1.2.3"), 0)
        self.assertEqual(compare_versions("1.10.0", "1.9.9"), 1)
        self.assertEqual(compare_versions("1.0.0-alpha", "1.0.0"), -1)
        self.assertEqual(compare_versions("1.0.0-alpha", "1.0.0-alpha.1"), -1)
        self.assertEqual(compare_versions("1.0.0-alpha.beta", "1.0.0-alpha.1"), 1)
        self.assertEqual(compare_versions("1.0.0-2", "1.0.0-10"), -1)
        self.assertEqual(compare_versions("1.0.0-1", "1.0.0-alpha"), -1)
        self.assertEqual(compare_versions("1.0.0+a", "1.0.0+b"), 0)


class TestMissingUnreleased(unittest.TestCase):
    def test_missing_unreleased_is_reported_at_document_level(self) -> None:
        report = check_changelog("## [1.0.0]\n")
        self.assertFalse(report.ok)
        self.assertEqual(report.findings[0].rule, "missing-unreleased")
        self.assertEqual(report.findings[0].line, 0)

    def test_unreleased_present_is_not_reported(self) -> None:
        self.assertNotIn("missing-unreleased", rules(GOOD))


class TestUnreleasedPosition(unittest.TestCase):
    def test_unreleased_after_release_is_reported(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n"
        findings = check_changelog(text).findings
        self.assertEqual([f.rule for f in findings], ["unreleased-not-first"])
        self.assertEqual(findings[0].line, 2)

    def test_duplicate_unreleased_is_reported(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [Unreleased]\n"
        findings = check_changelog(text).findings
        self.assertEqual([(f.rule, f.line) for f in findings], [("duplicate-version", 3)])


class TestSemverOrder(unittest.TestCase):
    def test_ascending_releases_are_reported(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n"
        findings = check_changelog(text).findings
        self.assertEqual([(f.rule, f.line) for f in findings], [("semver-order", 3)])
        self.assertIn("newest first", findings[0].message)

    def test_numeric_not_lexical_ordering(self) -> None:
        self.assertEqual(rules("## [Unreleased]\n## [1.10.0]\n## [1.9.0]\n"), [])
        self.assertEqual(
            rules("## [Unreleased]\n## [1.9.0]\n## [1.10.0]\n"), ["semver-order"]
        )

    def test_prerelease_before_final_is_order_violation(self) -> None:
        self.assertEqual(
            rules("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n"), []
        )
        self.assertEqual(
            rules("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n"), ["semver-order"]
        )

    def test_order_check_skips_invalid_versions(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [1.x]\n## [1.0.0]\n"
        self.assertEqual(rules(text), ["invalid-version"])


class TestInvalidVersion(unittest.TestCase):
    def test_malformed_version_is_reported_with_value(self) -> None:
        findings = check_changelog("## [Unreleased]\n## [v2]\n").findings
        self.assertEqual([f.rule for f in findings], ["invalid-version"])
        self.assertIn("'v2'", findings[0].message)

    def test_leading_zero_is_invalid(self) -> None:
        self.assertEqual(rules("## [Unreleased]\n## [01.0.0]\n"), ["invalid-version"])

    def test_two_part_version_is_invalid(self) -> None:
        self.assertEqual(rules("## [Unreleased]\n## [1.2]\n"), ["invalid-version"])


class TestInvalidDate(unittest.TestCase):
    def test_impossible_date_is_reported(self) -> None:
        findings = check_changelog("## [Unreleased]\n## [1.0.0] - 2024-02-30\n").findings
        self.assertEqual([f.rule for f in findings], ["invalid-date"])
        self.assertEqual(findings[0].line, 2)

    def test_non_iso_date_is_reported(self) -> None:
        self.assertEqual(
            rules("## [Unreleased]\n## [1.0.0] - 01/02/2024\n"), ["invalid-date"]
        )

    def test_missing_date_is_not_reported(self) -> None:
        self.assertEqual(rules("## [Unreleased]\n## [1.0.0]\n"), [])

    def test_leap_day_is_valid(self) -> None:
        self.assertEqual(rules("## [Unreleased]\n## [1.0.0] - 2024-02-29\n"), [])


class TestDuplicates(unittest.TestCase):
    def test_duplicate_version_points_at_first_occurrence(self) -> None:
        findings = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n").findings
        self.assertEqual([(f.rule, f.line) for f in findings], [("duplicate-version", 3)])
        self.assertIn("line 2", findings[0].message)

    def test_duplicate_by_precedence_ignores_build_metadata(self) -> None:
        self.assertEqual(
            rules("## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n"), ["duplicate-version"]
        )

    def test_same_core_different_prerelease_is_not_duplicate(self) -> None:
        self.assertEqual(
            rules("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n"), []
        )


class TestDeterminismAndOrdering(unittest.TestCase):
    def test_empty_document_reports_missing_unreleased_only(self) -> None:
        report = check_changelog("")
        self.assertEqual(report.headings, ())
        self.assertEqual([f.rule for f in report.findings], ["missing-unreleased"])

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = "## [1.0.0] - 2024-13-01\n## [1.0.0]\n"
        findings = check_changelog(text).findings
        self.assertEqual(
            [(f.line, f.rule) for f in findings],
            [(0, "missing-unreleased"), (1, "invalid-date"), (2, "duplicate-version")],
        )

    def test_repeated_calls_are_identical(self) -> None:
        self.assertEqual(check_changelog(GOOD), check_changelog(GOOD))

    def test_finding_is_frozen_value(self) -> None:
        finding = ChangelogFinding("x", 1, "m")
        self.assertEqual(finding, ChangelogFinding("x", 1, "m"))


class TestInvalidInputs(unittest.TestCase):
    def test_check_rejects_non_string(self) -> None:
        for bad in (None, 1, b"## [Unreleased]", ["## [Unreleased]"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ChangelogGuardError):
                    check_changelog(bad)  # type: ignore[arg-type]

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(ChangelogGuardError) as ctx:
            parse_changelog(3)  # type: ignore[arg-type]
        self.assertIn("int", str(ctx.exception))

    def test_compare_rejects_invalid_semver(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "'nope'"):
            compare_versions("nope", "1.0.0")
        with self.assertRaisesRegex(ChangelogGuardError, "'x'"):
            compare_versions("1.0.0", "x")

    def test_compare_rejects_non_string(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            compare_versions(1, "1.0.0")  # type: ignore[arg-type]

    def test_guard_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ChangelogGuardError, ValueError))


if __name__ == "__main__":
    unittest.main()
