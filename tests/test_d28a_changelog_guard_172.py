import unittest

from repo_ready.d28a_changelog_guard_172 import (
    GuardIssue,
    SemVer,
    check_changelog,
    parse_headings,
)

VALID = """\
# Changelog

## [Unreleased]
### Added
- something

## [1.2.0] - 2024-03-01
## [1.2.0-rc.1] - 2024-02-01
## [1.1.0] - 2024-01-15
## 1.0.0 - 2023-12-31
"""


def codes(text, **kwargs):
    return [issue.code for issue in check_changelog(text, **kwargs).issues]


class SemVerTests(unittest.TestCase):
    def test_parse_full_version(self):
        version = SemVer.parse("1.2.3-alpha.1+build.5")
        self.assertEqual(version, SemVer(1, 2, 3, ("alpha", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-alpha.1+build.5")

    def test_precedence_follows_semver_spec(self):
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
        keys = [SemVer.parse(text).precedence for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self):
        self.assertEqual(
            SemVer.parse("1.0.0+a").precedence, SemVer.parse("1.0.0+b").precedence
        )

    def test_invalid_versions_rejected(self):
        for text in ["", "1", "1.0", "01.0.0", "1.0.0-", "1.0.0-01", "v1.0.0", "1.0.0+", "١.0.0"]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "invalid semantic version"):
                    SemVer.parse(text)

    def test_non_string_rejected(self):
        with self.assertRaisesRegex(TypeError, "version must be a str, got int"):
            SemVer.parse(100)


class ParseHeadingsTests(unittest.TestCase):
    def test_parses_unreleased_and_releases_in_order(self):
        headings = parse_headings(VALID)
        self.assertEqual(
            [(h.line, str(h.version) if h.version else None, h.date) for h in headings],
            [
                (3, None, None),
                (7, "1.2.0", "2024-03-01"),
                (8, "1.2.0-rc.1", "2024-02-01"),
                (9, "1.1.0", "2024-01-15"),
                (10, "1.0.0", "2023-12-31"),
            ],
        )
        self.assertTrue(headings[0].is_unreleased)
        self.assertFalse(headings[1].is_unreleased)

    def test_empty_input(self):
        self.assertEqual(parse_headings(""), ())

    def test_ignores_fenced_code_and_non_release_headings(self):
        text = "## About\n```\n## [9.9.9] - 2024-01-01\n```\n### [8.0.0]\n## [1.0.0]\n"
        headings = parse_headings(text)
        self.assertEqual([h.line for h in headings], [6])
        self.assertIsNone(headings[0].date)

    def test_accepts_v_prefix_and_bom(self):
        headings = parse_headings(chr(0xFEFF) + "## [v2.0.0] - 2024-01-01\n")
        self.assertEqual(headings[0].version, SemVer(2, 0, 0))

    def test_non_string_rejected(self):
        with self.assertRaisesRegex(TypeError, "changelog text must be a str, got NoneType"):
            parse_headings(None)


class CheckChangelogTests(unittest.TestCase):
    def test_valid_changelog_is_ok(self):
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.headings), 5)

    def test_empty_input_reports_missing_unreleased(self):
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues,
            (GuardIssue(None, "missing-unreleased", "missing ## [Unreleased] section"),),
        )

    def test_unreleased_can_be_optional(self):
        self.assertEqual(codes("## [1.0.0] - 2024-01-01\n", require_unreleased=False), [])
        self.assertEqual(codes("", require_unreleased=False), [])

    def test_unreleased_must_be_first(self):
        report = check_changelog("## [1.0.0] - 2024-01-01\n## [Unreleased]\n")
        self.assertEqual([(i.line, i.code) for i in report.issues], [(2, "unreleased-not-first")])

    def test_duplicate_unreleased(self):
        report = check_changelog("## [Unreleased]\n## Unreleased\n")
        self.assertEqual([(i.line, i.code) for i in report.issues], [(2, "duplicate-unreleased")])
        self.assertIn("first on line 1", report.issues[0].message)

    def test_unreleased_with_date(self):
        self.assertEqual(codes("## [Unreleased] - 2024-01-01\n"), ["unreleased-dated"])

    def test_duplicate_version(self):
        text = "## [Unreleased]\n## [1.0.0] - 2024-02-01\n## [1.0.0+build] - 2024-01-01\n"
        report = check_changelog(text)
        self.assertEqual(
            report.issues,
            (
                GuardIssue(
                    3,
                    "duplicate-version",
                    "duplicate version 1.0.0+build (first on line 2)",
                ),
            ),
        )

    def test_version_order(self):
        text = "## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n## [0.9.0]\n"
        report = check_changelog(text)
        self.assertEqual([(i.line, i.code) for i in report.issues], [(3, "version-order")])
        self.assertIn("1.1.0 is newer than 1.0.0 on line 2", report.issues[0].message)

    def test_prerelease_must_follow_its_final_release(self):
        text = "## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n"
        self.assertEqual(codes(text), ["version-order"])

    def test_malformed_headings(self):
        text = "## [Unreleased]\n## [1.0] - 2024-01-01\n## 1.0.0 2024-01-01\n## [01.0.0]\n"
        report = check_changelog(text)
        self.assertEqual(
            [(i.line, i.code) for i in report.issues],
            [(2, "malformed-heading"), (3, "malformed-heading"), (4, "malformed-heading")],
        )
        self.assertEqual(report.issues[0].message, "malformed release heading: '[1.0] - 2024-01-01'")
        self.assertEqual(len(report.headings), 1)

    def test_invalid_dates(self):
        text = "## [Unreleased]\n## [1.0.1] - 2024-02-30\n## [1.0.0] - 24-01-01\n"
        report = check_changelog(text)
        self.assertEqual(
            [(i.line, i.code) for i in report.issues],
            [(2, "invalid-date"), (3, "invalid-date")],
        )
        self.assertIn("'2024-02-30' for 1.0.1", report.issues[0].message)

    def test_boundary_versions(self):
        text = "## [Unreleased]\n## [0.0.1]\n## [0.0.0]\n"
        self.assertEqual(codes(text), [])

    def test_issues_sorted_deterministically(self):
        text = "## [1.0.0]\n## [1.0.0]\n## [2.0.0] - bad\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(
            [(i.line, i.code) for i in report.issues],
            [
                (2, "duplicate-version"),
                (3, "invalid-date"),
                (3, "version-order"),
                (4, "unreleased-not-first"),
            ],
        )
        self.assertEqual(report, check_changelog(text))

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(TypeError, "changelog text must be a str, got bytes"):
            check_changelog(b"## [Unreleased]")
        with self.assertRaisesRegex(TypeError, "require_unreleased must be a bool, got int"):
            check_changelog("", require_unreleased=1)


if __name__ == "__main__":
    unittest.main()
