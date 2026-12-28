import dataclasses
import datetime
import unittest

from repo_ready.d28a_changelog_guard_122 import (
    ChangelogGuardError,
    ChangelogHeading,
    Finding,
    GuardReport,
    Semver,
    check_changelog,
    parse_headings,
)

VALID = """# Changelog

## [Unreleased]

### Added
- something

## [1.2.0] - 2024-05-01
## [1.1.0-rc.1] - 2024-04-01
## [1.0.0]
"""


def codes(report: GuardReport) -> list[tuple[int, str]]:
    return [(f.line, f.code) for f in report.findings]


class TestSemver(unittest.TestCase):
    def test_parse_full_version(self) -> None:
        version = Semver.parse("1.2.3-alpha.10+build.5")
        self.assertEqual(version, Semver(1, 2, 3, ("alpha", 10), "build.5"))
        self.assertEqual(str(version), "1.2.3-alpha.10+build.5")

    def test_parse_boundary_zero_version(self) -> None:
        self.assertEqual(Semver.parse("0.0.0"), Semver(0, 0, 0))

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
            "1.10.0",
            "2.0.0",
        ]
        keys = [Semver.parse(text).precedence_key() for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(
            Semver.parse("1.0.0+a").precedence_key(),
            Semver.parse("1.0.0+b").precedence_key(),
        )

    def test_invalid_versions(self) -> None:
        for text in ("", "1.2", "v1.2.3", "01.2.3", "1.2.3-", "1.2.3-01", " 1.2.3", "1.2.3+"):
            with self.subTest(text=text):
                with self.assertRaises(ChangelogGuardError) as ctx:
                    Semver.parse(text)
                self.assertEqual(str(ctx.exception), f"invalid semantic version: {text!r}")

    def test_non_string_version(self) -> None:
        with self.assertRaisesRegex(TypeError, "version must be a str, got int"):
            Semver.parse(123)  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_happy_path(self) -> None:
        headings = parse_headings(VALID)
        self.assertEqual(
            headings,
            (
                ChangelogHeading(3, "Unreleased", None, None),
                ChangelogHeading(8, "1.2.0", Semver(1, 2, 0), datetime.date(2024, 5, 1)),
                ChangelogHeading(
                    9, "1.1.0-rc.1", Semver(1, 1, 0, ("rc", 1)), datetime.date(2024, 4, 1)
                ),
                ChangelogHeading(10, "1.0.0", Semver(1, 0, 0), None),
            ),
        )
        self.assertTrue(headings[0].is_unreleased)
        self.assertFalse(headings[1].is_unreleased)

    def test_empty_input(self) -> None:
        self.assertEqual(parse_headings(""), ())
        self.assertEqual(parse_headings("\n\n"), ())

    def test_ignores_non_release_headings_and_fences(self) -> None:
        text = "\n".join(
            [
                "# [Changelog]",
                "## Notes",
                "### [9.9.9]",
                "```",
                "## [not a version]",
                "```",
                "~~~~",
                "## [0.0.1]",
                "~~~",
                "~~~~",
                "## [1.0.0] - 2024-01-01",
            ]
        )
        headings = parse_headings(text)
        self.assertEqual([(h.line, h.label) for h in headings], [(11, "1.0.0")])

    def test_unreleased_is_case_insensitive_and_bom_tolerant(self) -> None:
        text = "\N{ZERO WIDTH NO-BREAK SPACE}## [unreleased]  \r\n  ## [UNRELEASED]"
        headings = parse_headings(text)
        self.assertEqual(
            [(h.line, h.label) for h in headings], [(1, "unreleased"), (2, "UNRELEASED")]
        )

    def test_malformed_headings_raise(self) -> None:
        cases = {
            "## [1.0.0": "line 1: malformed release heading '[1.0.0' "
            "(expected '## [VERSION] - YYYY-MM-DD')",
            "## [1.0.0] 2024-01-01": "line 1: malformed release heading "
            "'[1.0.0] 2024-01-01' (expected '## [VERSION] - YYYY-MM-DD')",
            "## []": "line 1: malformed release heading '[]' "
            "(expected '## [VERSION] - YYYY-MM-DD')",
            "## [Unreleased] - 2024-01-01": "line 1: Unreleased heading must not carry a date",
            "## [v1.0.0]": "line 1: invalid semantic version 'v1.0.0'",
            "## [1.0.0] - 2024-02-30": "line 1: version '1.0.0' has invalid date "
            "'2024-02-30' (expected YYYY-MM-DD)",
            "## [1.0.0] - 2024-1-01": "line 1: version '1.0.0' has invalid date "
            "'2024-1-01' (expected YYYY-MM-DD)",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ChangelogGuardError) as ctx:
                    parse_headings(text)
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_reports_first_malformed_heading(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "^line 2: invalid semantic version 'x'"):
            parse_headings("## [1.0.0]\n## [x]\n## [y]")

    def test_non_string_input(self) -> None:
        for value in (None, b"## [1.0.0]", ["## [1.0.0]"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "markdown_text must be a str"):
                    parse_headings(value)  # type: ignore[arg-type]


class TestCheckChangelog(unittest.TestCase):
    def test_valid_changelog(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.versions, ("1.2.0", "1.1.0-rc.1", "1.0.0"))

    def test_unreleased_only_is_valid(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]").ok)

    def test_empty_input_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.findings,
            (Finding(0, "missing-unreleased", "missing '## [Unreleased]' section"),),
        )
        self.assertEqual(report.headings, ())
        self.assertEqual(report.versions, ())

    def test_unreleased_after_release(self) -> None:
        report = check_changelog("## [1.0.0]\n## [Unreleased]")
        self.assertEqual(
            report.findings,
            (
                Finding(
                    2,
                    "unreleased-not-first",
                    "line 2: Unreleased section must precede all releases "
                    "(first release on line 1)",
                ),
            ),
        )

    def test_duplicate_unreleased(self) -> None:
        report = check_changelog("## [Unreleased]\n## [Unreleased]\n## [1.0.0]")
        self.assertEqual(
            report.findings,
            (
                Finding(
                    2,
                    "duplicate-unreleased",
                    "line 2: duplicate Unreleased section (first on line 1)",
                ),
            ),
        )

    def test_duplicate_version(self) -> None:
        report = check_changelog("## [Unreleased]\n## [2.0.0]\n## [1.0.0]\n## [2.0.0]")
        self.assertEqual(
            report.findings,
            (
                Finding(
                    4,
                    "duplicate-version",
                    "line 4: duplicate version '2.0.0' (first on line 2)",
                ),
            ),
        )

    def test_version_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n## [1.1.0]")
        self.assertEqual(
            report.findings,
            (
                Finding(
                    4,
                    "version-order",
                    "line 4: version '1.1.0' must be older than '1.0.0-rc.1' "
                    "on line 3 (releases must be newest first)",
                ),
            ),
        )

    def test_equal_precedence_is_out_of_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0+b]\n## [1.0.0+a]")
        self.assertEqual(codes(report), [(3, "version-order")])

    def test_malformed_headings_become_findings(self) -> None:
        report = check_changelog("## [Unreleased]\n## [nope]\n## [1.0.0] - 2024-13-01")
        self.assertEqual(codes(report), [(2, "invalid-version"), (3, "invalid-date")])
        self.assertEqual([h.line for h in report.headings], [1])

    def test_findings_sorted_deterministically(self) -> None:
        text = "## [1.0.0]\n## [2.0.0]\n## [Unreleased]\n## [bad]\n## [1.0.0]\n## [Unreleased]"
        report = check_changelog(text)
        self.assertEqual(
            codes(report),
            [
                (2, "version-order"),
                (3, "unreleased-not-first"),
                (4, "invalid-version"),
                (5, "duplicate-version"),
                (6, "duplicate-unreleased"),
            ],
        )
        self.assertEqual(report, check_changelog(text))

    def test_non_string_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "markdown_text must be a str, got NoneType"):
            check_changelog(None)  # type: ignore[arg-type]

    def test_results_are_frozen(self) -> None:
        report = check_changelog(VALID)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.headings[0].line = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
