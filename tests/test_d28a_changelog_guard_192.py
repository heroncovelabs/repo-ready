import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_192 import (
    ChangelogFinding,
    ChangelogHeading,
    ChangelogReport,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)


def codes(report: ChangelogReport) -> list:
    return [f.code for f in report.findings]


CLEAN = """\
# Changelog

## [Unreleased]

## [2.0.0] - 2024-03-01
### Added
- thing

## [1.2.0] - 2024-02-01

## [1.0.0] - 2024-01-01
"""


class TestParseSemver(unittest.TestCase):
    def test_plain_version(self):
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_prerelease_and_build(self):
        v = parse_semver("1.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-rc.1+build.5")

    def test_zero_is_allowed(self):
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_rejects_leading_zero(self):
        with self.assertRaises(ValueError):
            parse_semver("01.2.3")

    def test_rejects_leading_zero_numeric_prerelease(self):
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-01")

    def test_rejects_missing_component(self):
        with self.assertRaises(ValueError):
            parse_semver("1.2")

    def test_rejects_empty_prerelease_identifier(self):
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-alpha..1")

    def test_rejects_empty_string(self):
        with self.assertRaises(ValueError):
            parse_semver("")

    def test_rejects_surrounding_whitespace(self):
        with self.assertRaises(ValueError):
            parse_semver(" 1.0.0")
        with self.assertRaises(ValueError):
            parse_semver("1.0.0\n")

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_semver(1)
        with self.assertRaises(TypeError):
            parse_semver(None)

    def test_precedence_numeric_components(self):
        self.assertEqual(parse_semver("1.9.0").compare(parse_semver("1.10.0")), -1)
        self.assertEqual(parse_semver("1.0.9").compare(parse_semver("1.0.10")), -1)

    def test_prerelease_is_below_release(self):
        self.assertEqual(parse_semver("1.0.0-rc.1").compare(parse_semver("1.0.0")), -1)

    def test_semver_prerelease_spec_ordering(self):
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        versions = [parse_semver(s) for s in ordered]
        for lower, higher in zip(versions, versions[1:]):
            self.assertEqual(lower.compare(higher), -1, (lower, higher))
            self.assertEqual(higher.compare(lower), 1, (higher, lower))

    def test_numeric_prerelease_below_alphanumeric(self):
        self.assertEqual(parse_semver("1.0.0-2").compare(parse_semver("1.0.0-alpha")), -1)

    def test_build_metadata_ignored_for_precedence(self):
        self.assertEqual(parse_semver("1.0.0+a").compare(parse_semver("1.0.0+b")), 0)

    def test_compare_rejects_non_semver(self):
        with self.assertRaises(TypeError):
            parse_semver("1.0.0").compare("1.0.0")

    def test_semver_is_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_semver("1.0.0").major = 2


class TestParseHeadings(unittest.TestCase):
    def test_empty_input_has_no_headings(self):
        self.assertEqual(parse_headings(""), ())

    def test_document_order_and_fields(self):
        headings = parse_headings(CLEAN)
        self.assertEqual([h.kind for h in headings], ["unreleased", "release", "release", "release"])
        self.assertEqual([h.line_number for h in headings], [3, 5, 9, 11])
        release = headings[1]
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.semver, SemVer(2, 0, 0))
        self.assertEqual(release.date, "2024-03-01")
        self.assertIsNone(headings[0].version)
        self.assertIsNone(headings[0].semver)

    def test_bracketless_and_v_prefixed_versions(self):
        headings = parse_headings("## 1.0.0\n## v0.9.0 - 2020-01-01\n")
        self.assertEqual([h.version for h in headings], ["1.0.0", "0.9.0"])
        self.assertIsNone(headings[0].date)
        self.assertEqual(headings[1].date, "2020-01-01")

    def test_unreleased_case_insensitive(self):
        headings = parse_headings("## unreleased\n")
        self.assertEqual(headings[0].kind, "unreleased")

    def test_non_release_headings_skipped(self):
        text = "# Changelog\n## About\n### Added\n## [1.0.0]\n"
        headings = parse_headings(text)
        self.assertEqual([h.version for h in headings], ["1.0.0"])

    def test_headings_inside_fence_ignored(self):
        text = "```md\n## [9.9.9]\n```\n## [1.0.0]\n~~~\n## [8.8.8]\n~~~\n"
        self.assertEqual([h.version for h in parse_headings(text)], ["1.0.0"])

    def test_unclosed_fence_hides_rest_of_document(self):
        text = "```\n## [1.0.0]\n"
        self.assertEqual(parse_headings(text), ())

    def test_crlf_line_endings(self):
        headings = parse_headings("## [Unreleased]\r\n## [1.0.0]\r\n")
        self.assertEqual([h.line_number for h in headings], [1, 2])

    def test_malformed_version_kept_with_no_semver(self):
        headings = parse_headings("## [1.0]\n")
        self.assertEqual(headings[0].kind, "release")
        self.assertEqual(headings[0].version, "1.0")
        self.assertIsNone(headings[0].semver)

    def test_non_string_input_rejected(self):
        with self.assertRaises(TypeError):
            parse_headings(None)
        with self.assertRaises(TypeError):
            parse_headings(b"## [1.0.0]")

    def test_heading_is_frozen(self):
        h = parse_headings(CLEAN)[0]
        self.assertIsInstance(h, ChangelogHeading)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            h.kind = "release"


class TestCheckChangelog(unittest.TestCase):
    def test_clean_document_is_ok(self):
        report = check_changelog(CLEAN)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.headings), 4)

    def test_empty_input_reports_missing_unreleased(self):
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), ["missing-unreleased"])
        self.assertEqual(report.headings, ())

    def test_unreleased_only_is_ok(self):
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_missing_unreleased(self):
        report = check_changelog("## [1.0.0]\n")
        self.assertEqual(codes(report), ["missing-unreleased"])
        self.assertIsInstance(report.findings[0], ChangelogFinding)
        self.assertEqual(report.findings[0].line_number, 0)

    def test_duplicate_unreleased(self):
        report = check_changelog("## [Unreleased]\n## [Unreleased]\n")
        self.assertEqual(codes(report), ["duplicate-unreleased"])
        self.assertEqual(report.findings[0].line_number, 2)

    def test_unreleased_after_release(self):
        report = check_changelog("## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(codes(report), ["unreleased-not-first"])
        self.assertEqual(report.findings[0].line_number, 2)

    def test_invalid_version_reported_with_line(self):
        report = check_changelog("## [Unreleased]\n## [1.0]\n")
        self.assertEqual(codes(report), ["invalid-version"])
        self.assertEqual(report.findings[0].line_number, 2)

    def test_invalid_version_not_compared(self):
        report = check_changelog("## [Unreleased]\n## [2.0.0]\n## [1.x]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["invalid-version"])

    def test_duplicate_version(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["duplicate-version"])
        self.assertEqual(report.findings[0].line_number, 3)
        self.assertIn("line 2", report.findings[0].message)

    def test_duplicate_version_ignores_build_metadata(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n")
        self.assertEqual(codes(report), ["duplicate-version"])

    def test_duplicate_version_with_v_prefix(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## v1.0.0\n")
        self.assertEqual(codes(report), ["duplicate-version"])

    def test_non_adjacent_duplicate_reported_once(self):
        report = check_changelog("## [Unreleased]\n## [2.0.0]\n## [1.0.0]\n## [2.0.0]\n")
        self.assertEqual(codes(report), ["duplicate-version", "version-order"])

    def test_version_order_violation(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertEqual(codes(report), ["version-order"])
        self.assertEqual(report.findings[0].line_number, 3)

    def test_prerelease_order(self):
        ok = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertTrue(ok.ok)
        bad = check_changelog("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n")
        self.assertEqual(codes(bad), ["version-order"])

    def test_skipped_invalid_neighbour_does_not_hide_order(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.x]\n## [1.1.0]\n")
        self.assertEqual(codes(report), ["invalid-version", "version-order"])

    def test_findings_sorted_by_line(self):
        text = "## [1.0.0]\n## [1.0]\n## [Unreleased]\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(
            [(f.line_number, f.code) for f in report.findings],
            [(2, "invalid-version"), (3, "unreleased-not-first"), (4, "duplicate-unreleased")],
        )
        self.assertEqual(report, check_changelog(text))

    def test_output_is_deterministic(self):
        text = "## [1.0.0]\n## [1.0]\n## [1.0.0]\n"
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_report_headings_match_parse_headings(self):
        self.assertEqual(check_changelog(CLEAN).headings, parse_headings(CLEAN))

    def test_non_string_input_rejected(self):
        with self.assertRaises(TypeError):
            check_changelog(None)
        with self.assertRaises(TypeError):
            check_changelog(["## [Unreleased]"])

    def test_report_is_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            check_changelog("").findings = ()


if __name__ == "__main__":
    unittest.main()
