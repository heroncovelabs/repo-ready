import dataclasses
import datetime
import unittest

from repo_ready.d28a_changelog_guard_142 import (
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogIssue,
    ChangelogReport,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

VALID = """# Changelog

## [Unreleased]

### Added
- something new

## [1.10.0] - 2024-03-01
## [1.2.0] - 2024-02-01
## [1.0.0] - 2024-01-01
## [1.0.0-rc.1] - 2023-12-01
## [0.1.0]
"""


def codes(report: ChangelogReport) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in report.issues]


class TestParseSemver(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_semver("1.2.3-alpha.1+build.5")
        self.assertEqual(version, SemVer(1, 2, 3, ("alpha", 1), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-alpha.1+build.5")

    def test_v_prefix_and_whitespace(self) -> None:
        self.assertEqual(parse_semver(" v0.0.0 "), SemVer(0, 0, 0))

    def test_build_metadata_ignored_for_equality(self) -> None:
        self.assertEqual(parse_semver("1.0.0+a"), parse_semver("1.0.0+b"))

    def test_precedence_follows_semver_spec(self) -> None:
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "1.0.1",
            "1.1.0",
            "2.0.0",
        ]
        keys = [parse_semver(text).precedence_key() for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_invalid_versions(self) -> None:
        for bad in ["", "1", "1.2", "01.0.0", "1.0.0-", "1.0.0-01", "1.0.0+", "x.y.z"]:
            with self.subTest(bad=bad), self.assertRaises(ChangelogGuardError) as ctx:
                parse_semver(bad)
            self.assertEqual(str(ctx.exception), f"invalid semantic version: {bad!r}")
            self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "version must be a str, got int"):
            parse_semver(1)  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_happy_path(self) -> None:
        headings, issues = parse_headings(VALID)
        self.assertEqual(issues, ())
        self.assertEqual(
            headings[:2],
            (
                ChangelogHeading(3, None),
                ChangelogHeading(8, SemVer(1, 10, 0), datetime.date(2024, 3, 1)),
            ),
        )
        self.assertTrue(headings[0].is_unreleased)
        self.assertEqual(headings[-1], ChangelogHeading(12, SemVer(0, 1, 0)))

    def test_empty_input(self) -> None:
        self.assertEqual(parse_headings(""), ((), ()))

    def test_ignores_non_release_headings_and_fences(self) -> None:
        text = (
            "# [1.0.0]\n"
            "## About\n"
            "### [2.0.0] - 2024-01-01\n"
            "```\n"
            "## [9.9.9] - 2024-01-01\n"
            "```\n"
            "~~~~\n"
            "## [bad]\n"
            "~~~~\n"
            "##[1.0.0]\n"
        )
        self.assertEqual(parse_headings(text), ((), ()))

    def test_bom_and_case_insensitive_unreleased(self) -> None:
        headings, _ = parse_headings(chr(0xFEFF) + "## [unreleased]\n")
        self.assertEqual(headings, (ChangelogHeading(1, None),))

    def test_malformed_headings(self) -> None:
        text = (
            "## [Unreleased] - 2024-01-01\n"
            "## [1.0]\n"
            "## [1.0.0] 2024-01-01\n"
            "## [1.0.0] - 2024-02-30\n"
            "## [1.0.0] - 20240101\n"
            "## []\n"
        )
        headings, issues = parse_headings(text)
        self.assertEqual(headings, ())
        self.assertEqual(
            [issue.message for issue in issues],
            [
                "line 1: unexpected text after Unreleased heading: '- 2024-01-01'",
                "line 2: invalid semantic version: '1.0'",
                "line 3: expected ' - YYYY-MM-DD' after version '1.0.0', "
                "got '2024-01-01'",
                "line 4: invalid date '2024-02-30' for version '1.0.0' "
                "(expected YYYY-MM-DD)",
                "line 5: invalid date '20240101' for version '1.0.0' "
                "(expected YYYY-MM-DD)",
                "line 6: invalid semantic version: ''",
            ],
        )
        self.assertEqual({issue.code for issue in issues}, {"malformed-heading"})

    def test_rejects_non_string(self) -> None:
        for bad in [None, b"## [Unreleased]", ["## [Unreleased]"]]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_headings(bad)  # type: ignore[arg-type]


class TestCheckChangelog(unittest.TestCase):
    def test_valid_changelog(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertTrue(report.has_unreleased)
        self.assertEqual(
            report.versions, ("1.10.0", "1.2.0", "1.0.0", "1.0.0-rc.1", "0.1.0")
        )

    def test_unreleased_only(self) -> None:
        report = check_changelog("## [Unreleased]\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.versions, ())

    def test_empty_input_reports_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertFalse(report.has_unreleased)
        self.assertEqual(
            report.issues,
            (
                ChangelogIssue(
                    0,
                    "missing-unreleased",
                    "missing Unreleased section (expected a '## [Unreleased]' heading)",
                ),
            ),
        )

    def test_duplicate_and_misplaced_unreleased(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(
            codes(report), [(2, "unreleased-position"), (3, "duplicate-unreleased")]
        )
        self.assertEqual(
            report.issues[0].message,
            "line 2: Unreleased section must precede all releases "
            "(first release on line 1)",
        )
        self.assertEqual(
            report.issues[1].message,
            "line 3: duplicate Unreleased section (first on line 2)",
        )

    def test_duplicate_versions(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [v1.0.0+build]\n## [0.9.0]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [(3, "duplicate-version")])
        self.assertEqual(
            report.issues[0].message,
            "line 3: duplicate version '1.0.0+build' (first on line 2)",
        )

    def test_version_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n## [0.1.0]\n## [0.2.0]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [(3, "version-order"), (5, "version-order")])
        self.assertEqual(
            report.issues[0].message,
            "line 3: version '1.0.0' is newer than '1.0.0-rc.1' on line 2 "
            "(releases must be listed newest first)",
        )

    def test_numeric_not_lexicographic_ordering(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.9.0]\n## [1.10.0]\n")
        self.assertEqual(codes(report), [(3, "version-order")])

    def test_malformed_heading_is_reported_and_skipped(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [oops]\n## [1.0.0]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [(3, "malformed-heading")])
        self.assertEqual(report.versions, ("2.0.0", "1.0.0"))

    def test_issues_sorted_by_line_then_code(self) -> None:
        text = "## [1.0.0]\n## [2.0.0]\n## [1.0.0]\n## [x]\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(
            codes(report),
            [
                (2, "version-order"),
                (3, "duplicate-version"),
                (4, "malformed-heading"),
                (5, "unreleased-position"),
            ],
        )

    def test_deterministic(self) -> None:
        text = "## [0.1.0]\n## [0.2.0]\n## [0.2.0]\n"
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_report_is_frozen(self) -> None:
        report = check_changelog("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "markdown must be a str, got NoneType"):
            check_changelog(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
