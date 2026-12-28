import unittest

from repo_ready.d28a_changelog_guard_112 import (
    ChangelogGuardError,
    GuardIssue,
    Heading,
    Version,
    check_changelog,
    parse_headings,
    parse_version,
)

VALID = """\
# Changelog

## [Unreleased]
### Added
- something

## [1.10.0] - 2024-03-01
## [1.2.0] - 2024-02-01
## [1.0.0] - 2024-01-01
## [1.0.0-rc.1] - 2023-12-01
## [0.1.0]
"""


def codes(text: str, **kwargs) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in check_changelog(text, **kwargs).issues]


class TestParseVersion(unittest.TestCase):
    def test_parses_components(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))
        self.assertEqual(
            parse_version("1.0.0-alpha.1+build.5"), Version(1, 0, 0, ("alpha", 1), "build.5")
        )
        self.assertEqual(str(parse_version("1.0.0-alpha.1+build.5")), "1.0.0-alpha.1+build.5")

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "999999999999.0.1"
        self.assertEqual(parse_version(big).major, 999999999999)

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
        keys = [parse_version(text).precedence for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(parse_version("1.0.0+a").precedence, parse_version("1.0.0+b").precedence)

    def test_rejects_invalid_versions(self) -> None:
        for text in ("", "1", "1.2", "v1.2.3", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3+", " 1.2.3", "1.2.3.4"):
            with self.subTest(text=text), self.assertRaisesRegex(ChangelogGuardError, "invalid semantic version"):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaisesRegex(ChangelogGuardError, "must be a string"):
                parse_version(value)


class TestParseHeadings(unittest.TestCase):
    def test_extracts_level_two_headings_in_order(self) -> None:
        headings = parse_headings(VALID)
        self.assertEqual(
            [(h.line, h.label) for h in headings],
            [(3, "Unreleased"), (7, "1.10.0"), (8, "1.2.0"), (9, "1.0.0"), (10, "1.0.0-rc.1"), (11, "0.1.0")],
        )
        self.assertTrue(headings[0].is_unreleased)
        self.assertIsNone(headings[0].version)
        self.assertEqual(headings[1].version, Version(1, 10, 0))

    def test_empty_input(self) -> None:
        self.assertEqual(parse_headings(""), ())
        self.assertEqual(parse_headings("\n\n"), ())

    def test_heading_variants(self) -> None:
        text = chr(0xFEFF) + "## [Unreleased](https://example.test/compare)\r\n##   1.0.0 - 2024-01-01  \r\n   ## [ 0.9.0 ]\r\n"
        self.assertEqual(
            parse_headings(text),
            (
                Heading(1, "Unreleased", None),
                Heading(2, "1.0.0", Version(1, 0, 0)),
                Heading(3, "0.9.0", Version(0, 9, 0)),
            ),
        )

    def test_ignores_other_levels_and_fenced_code(self) -> None:
        text = "# 9.9.9\n### 8.8.8\n```\n## [7.7.7]\n~~~\n## [6.6.6]\n```\n~~~\n## [5.5.5]\n~~~\n## [1.0.0]\n"
        self.assertEqual([h.label for h in parse_headings(text)], ["1.0.0"])

    def test_malformed_heading_has_no_version(self) -> None:
        self.assertEqual(
            parse_headings("## About\n## \n"), (Heading(1, "About", None), Heading(2, "", None))
        )
        self.assertEqual(codes("## [Unreleased]\n## \n"), [(2, "malformed-version")])

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "changelog text must be a string"):
            parse_headings(["## [1.0.0]"])


class TestCheckChangelog(unittest.TestCase):
    def test_valid_changelog_passes(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.headings), 6)

    def test_empty_input_requires_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues, (GuardIssue(0, "missing-unreleased", "no '## [Unreleased]' section found"),)
        )
        self.assertTrue(check_changelog("", require_unreleased=False).ok)

    def test_missing_unreleased_can_be_optional(self) -> None:
        text = "## [1.0.0]\n## [0.1.0]\n"
        self.assertEqual(codes(text), [(0, "missing-unreleased")])
        self.assertEqual(codes(text, require_unreleased=False), [])

    def test_unreleased_must_be_first_and_unique(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## [unreleased]\n"
        self.assertEqual(codes(text), [(2, "unreleased-not-first"), (3, "duplicate-unreleased")])

    def test_malformed_version(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0]\n## Notes\n")
        self.assertEqual([(i.line, i.code) for i in report.issues], [(2, "malformed-version"), (3, "malformed-version")])
        self.assertIn("'1.0'", report.issues[0].message)

    def test_duplicate_versions(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0+build.2]\n## [0.1.0]\n")
        self.assertEqual(
            report.issues,
            (
                GuardIssue(
                    3, "duplicate-version", "version 1.0.0+build.2 at line 3 duplicates 1.0.0 at line 2"
                ),
            ),
        )

    def test_ascending_order_is_reported(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n## [0.9.0]\n")
        self.assertEqual(
            report.issues,
            (GuardIssue(3, "version-order", "version 1.1.0 at line 3 must be lower than 1.0.0 at line 2"),),
        )

    def test_prerelease_must_follow_its_release(self) -> None:
        self.assertEqual(
            codes("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n"), [(3, "version-order")]
        )

    def test_issues_sorted_deterministically(self) -> None:
        text = "## [0.1.0]\n## [bad]\n## [0.2.0]\n## [0.1.0]\n## [Unreleased]\n"
        expected = [
            (2, "malformed-version"),
            (3, "version-order"),
            (4, "duplicate-version"),
            (5, "unreleased-not-first"),
        ]
        self.assertEqual(codes(text), expected)
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "changelog text must be a string"):
            check_changelog(None)
        for flag in (1, None, "yes"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ChangelogGuardError, "require_unreleased must be a bool"):
                check_changelog("", require_unreleased=flag)


if __name__ == "__main__":
    unittest.main()
