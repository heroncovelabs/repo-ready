import datetime
import unittest

from repo_ready.d28a_changelog_guard_052 import (
    ChangelogHeading,
    GuardIssue,
    Version,
    check_changelog,
    parse_headings,
    parse_version,
)

VALID = """# Changelog

## [Unreleased]

### Added

- Upcoming feature.

## [1.2.0] - 2026-01-02

- Shiny new feature.

## [1.1.0-rc.1] - 2025-12-01

## [1.0.0] - 2025-01-01

- Initial release.
"""


def codes(text: str, **kwargs: bool) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in check_changelog(text, **kwargs).issues]


class ParseVersionTests(unittest.TestCase):
    def test_parses_core_prerelease_and_build(self) -> None:
        self.assertEqual(
            parse_version("1.2.3-rc.1+build.5"),
            Version(1, 2, 3, ("rc", 1), ("build", "5")),
        )
        self.assertEqual(str(parse_version("1.2.3-rc.1+build.5")), "1.2.3-rc.1+build.5")

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "1" + "0" * 30
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))

    def test_rejects_malformed_versions(self) -> None:
        for text in [
            "",
            "1",
            "1.2",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.3-",
            "1.2.3-rc..1",
            "1.2.3-01",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-r" + chr(0xE9),
            chr(0x0661) + ".2.3",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_leading_zero_message_is_clear(self) -> None:
        with self.assertRaisesRegex(ValueError, "leading zero"):
            parse_version("1.0.0-alpha.007")

    def test_rejects_non_string(self) -> None:
        for value in [None, 123, b"1.0.0"]:
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "must be a str"):
                parse_version(value)  # type: ignore[arg-type]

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
        keys = [parse_version(text).precedence for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence, parse_version("1.0.0+b").precedence
        )


class ParseHeadingsTests(unittest.TestCase):
    def test_parses_valid_document(self) -> None:
        headings = parse_headings(VALID)
        self.assertEqual(
            headings,
            (
                ChangelogHeading(3, "[Unreleased]", is_unreleased=True),
                ChangelogHeading(
                    9, "[1.2.0] - 2026-01-02", version=Version(1, 2, 0),
                    date=datetime.date(2026, 1, 2),
                ),
                ChangelogHeading(
                    13, "[1.1.0-rc.1] - 2025-12-01", version=Version(1, 1, 0, ("rc", 1)),
                    date=datetime.date(2025, 12, 1),
                ),
                ChangelogHeading(
                    15, "[1.0.0] - 2025-01-01", version=Version(1, 0, 0),
                    date=datetime.date(2025, 1, 1),
                ),
            ),
        )

    def test_empty_and_heading_free_inputs(self) -> None:
        self.assertEqual(parse_headings(""), ())
        self.assertEqual(parse_headings("# Changelog\n\n### Added\n- x\n"), ())

    def test_unbracketed_and_undated_releases(self) -> None:
        headings = parse_headings("## Unreleased\n## 1.0.0 - 2025-01-01\n## [0.9.0]\n")
        self.assertTrue(headings[0].is_unreleased)
        self.assertEqual(headings[1].version, Version(1, 0, 0))
        self.assertEqual(headings[1].date, datetime.date(2025, 1, 1))
        self.assertEqual(headings[2].version, Version(0, 9, 0))
        self.assertIsNone(headings[2].date)
        self.assertTrue(all(heading.error is None for heading in headings))

    def test_ignores_fenced_code_bom_and_crlf(self) -> None:
        text = (
            chr(0xFEFF) + "## [Unreleased]\r\n"
            "```md\r\n## [9.9.9]\r\n```\r\n"
            "~~~~\r\n## nonsense\r\n~~~\r\n## still fenced\r\n~~~~\r\n"
            "## [1.0.0] - 2025-01-01\r\n"
        )
        headings = parse_headings(text)
        self.assertEqual([heading.line for heading in headings], [1, 10])
        self.assertTrue(headings[0].is_unreleased)
        self.assertEqual(headings[1].version, Version(1, 0, 0))

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "changelog text must be a str, got bytes"):
            parse_headings(b"## [1.0.0]")  # type: ignore[arg-type]


class CheckChangelogTests(unittest.TestCase):
    def test_valid_document_passes(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.headings), 4)

    def test_empty_input(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues,
            (GuardIssue(0, "missing-unreleased", "no '## [Unreleased]' section found"),),
        )
        self.assertTrue(check_changelog("", require_unreleased=False).ok)

    def test_missing_unreleased(self) -> None:
        text = "## [1.0.0] - 2025-01-01\n"
        self.assertEqual(codes(text), [(0, "missing-unreleased")])
        self.assertEqual(codes(text, require_unreleased=False), [])

    def test_unreleased_not_first_and_duplicated(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## unreleased\n"
        self.assertEqual(
            codes(text), [(2, "unreleased-not-first"), (3, "duplicate-unreleased")]
        )
        issue = check_changelog(text).issues[1]
        self.assertEqual(issue.message, "duplicate Unreleased section (first on line 2)")

    def test_duplicate_versions(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [0.9.0]\n## [1.0.0+build.7] - 2025-01-01\n"
        report = check_changelog(text)
        self.assertEqual(
            report.issues,
            (
                GuardIssue(
                    4,
                    "duplicate-version",
                    "version 1.0.0+build.7 duplicates the release on line 2",
                ),
            ),
        )

    def test_out_of_order_versions(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n## [2.0.0]\n## [0.1.0]\n"
        report = check_changelog(text)
        self.assertEqual(
            report.issues,
            (
                GuardIssue(
                    4,
                    "version-order",
                    "version 2.0.0 must be lower than 1.0.0-rc.1 (line 3); "
                    "releases must be listed newest first",
                ),
            ),
        )

    def test_malformed_headings(self) -> None:
        text = (
            "## [Unreleased] - soon\n"
            "## [v1.0.0] - 2025-01-01\n"
            "## [0.9.0] - 2025-02-30\n"
            "## [0.8.0] 2025-01-01\n"
            "## [0.7.0] - 25-01-01\n"
            "## About\n"
            "## []\n"
        )
        report = check_changelog(text)
        self.assertEqual(
            [(issue.line, issue.code) for issue in report.issues],
            [(0, "missing-unreleased")] + [(n, "malformed-heading") for n in range(1, 8)],
        )
        messages = [issue.message for issue in report.issues[1:]]
        self.assertEqual(
            messages,
            [
                "unexpected text after Unreleased: '- soon'",
                "invalid semantic version 'v1.0.0'",
                "invalid release date '2025-02-30'",
                "expected ' - YYYY-MM-DD' after version, got '2025-01-01'",
                "invalid release date '25-01-01'",
                "invalid semantic version 'About'",
                "invalid semantic version ''",
            ],
        )

    def test_malformed_date_still_participates_in_ordering(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - bad\n## [1.0.0]\n"
        self.assertEqual(codes(text), [(2, "malformed-heading"), (3, "duplicate-version")])

    def test_issues_sorted_deterministically(self) -> None:
        text = "## [0.1.0]\n## [0.2.0]\n## [Unreleased]\n## [0.1.0]\n## nope\n"
        expected = [
            (2, "version-order"),
            (3, "unreleased-not-first"),
            (4, "duplicate-version"),
            (5, "malformed-heading"),
        ]
        self.assertEqual(codes(text), expected)
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(TypeError, "changelog text must be a str, got NoneType"):
            check_changelog(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "require_unreleased must be a bool, got int"):
            check_changelog(VALID, require_unreleased=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
