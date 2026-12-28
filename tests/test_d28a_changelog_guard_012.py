import datetime
import unittest

from repo_ready.d28a_changelog_guard_012 import (
    ChangelogHeading,
    GuardIssue,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

VALID = """\
# Changelog

## [Unreleased]
### Added
- something

## [1.10.0] - 2024-03-01
## [1.2.0] - 2024-02-01
## [1.2.0-rc.2] - 2024-01-20
## [1.2.0-rc.1] - 2024-01-10
## v1.1.0 - 2024-01-01
## [0.1.0]

## About
"""


def codes(markdown: str, **kwargs: object) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in check_changelog(markdown, **kwargs).issues]


class TestParseSemver(unittest.TestCase):
    def test_parses_all_parts(self) -> None:
        self.assertEqual(
            parse_semver("v1.2.3-alpha.10+build.7"),
            SemVer(1, 2, 3, ("alpha", 10), ("build", "7")),
        )
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_str_round_trips(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-0.3.7", "1.0.0-x-y.1+meta.01"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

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
        keys = [parse_semver(text).precedence for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(parse_semver("1.0.0+a").precedence, parse_semver("1.0.0+b").precedence)

    def test_rejects_malformed(self) -> None:
        for text in ("", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.3-01", "1.2.3-", "1.2.3+", "a.b.c", " 1.2.3"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "invalid semantic version"):
                parse_semver(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_semver(value)  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_extracts_release_headings_in_order(self) -> None:
        headings = parse_headings(VALID)
        self.assertEqual(
            [(h.line, None if h.version is None else str(h.version)) for h in headings],
            [(3, None), (7, "1.10.0"), (8, "1.2.0"), (9, "1.2.0-rc.2"), (10, "1.2.0-rc.1"), (11, "1.1.0"), (12, "0.1.0")],
        )
        self.assertTrue(headings[0].is_unreleased)
        self.assertEqual(headings[1].date, datetime.date(2024, 3, 1))
        self.assertIsNone(headings[-1].date)

    def test_empty_and_non_release_inputs(self) -> None:
        for text in ("", "\n\n", "# Changelog\n### 1.0.0\n## Notes\n- 1.0.0\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_headings(text), ())

    def test_ignores_fenced_code_bom_and_crlf(self) -> None:
        text = chr(0xFEFF) + "## [Unreleased]\r\n```md\r\n## [9.9.9]\r\n```\r\n~~~~\r\n## [8.0.0]\r\n~~~\r\n~~~~\r\n## 1.0.0\r\n"
        self.assertEqual(
            parse_headings(text),
            (
                ChangelogHeading(1, "[Unreleased]", None, None),
                ChangelogHeading(9, "1.0.0", SemVer(1, 0, 0), None),
            ),
        )

    def test_unreleased_variants(self) -> None:
        for title in ("[Unreleased]", "[ unreleased ]", "UNRELEASED"):
            with self.subTest(title=title):
                self.assertTrue(parse_headings(f"## {title}\n")[0].is_unreleased)

    def test_raises_on_malformed_heading(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^line 2: invalid semantic version"):
            parse_headings("## [Unreleased]\n## [1.0]\n")

    def test_rejects_non_string(self) -> None:
        for value in (None, ["## [1.0.0]"]):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "markdown must be a str"):
                parse_headings(value)  # type: ignore[arg-type]


class TestCheckChangelog(unittest.TestCase):
    def test_valid_changelog(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.versions, ("1.10.0", "1.2.0", "1.2.0-rc.2", "1.2.0-rc.1", "1.1.0", "0.1.0"))

    def test_empty_input(self) -> None:
        self.assertEqual(codes(""), [(0, "missing-unreleased")])
        self.assertTrue(check_changelog("", require_unreleased=False).ok)

    def test_missing_unreleased(self) -> None:
        report = check_changelog("## [1.0.0] - 2024-01-01\n")
        self.assertEqual(
            report.issues,
            (GuardIssue(0, "missing-unreleased", "missing Unreleased section (expected a '## [Unreleased]' heading)"),),
        )
        self.assertTrue(check_changelog("## [1.0.0] - 2024-01-01\n", require_unreleased=False).ok)

    def test_duplicate_and_misplaced_unreleased(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## [Unreleased]\n"
        self.assertEqual(codes(text), [(2, "unreleased-order"), (3, "duplicate-unreleased")])

    def test_duplicate_versions(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## v1.0.0 - 2024-01-01\n"
        report = check_changelog(text)
        self.assertEqual(
            report.issues,
            (GuardIssue(3, "duplicate-version", "duplicate version '1.0.0' (first on line 2)"),),
        )

    def test_version_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n## [1.0.0-rc.1]\n## [1.0.0-rc.2]\n"
        report = check_changelog(text)
        self.assertEqual([(i.line, i.code) for i in report.issues], [(3, "version-order"), (5, "version-order")])
        self.assertIn("'1.1.0' must be older than '1.0.0' on line 2", report.issues[0].message)

    def test_equal_precedence_with_different_build_is_out_of_order(self) -> None:
        self.assertEqual(codes("## [Unreleased]\n## [1.0.0+b]\n## [1.0.0+a]\n"), [(3, "version-order")])

    def test_malformed_headings_are_reported_and_skipped(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0]\n"
            "## [2.0.0] - 2024-02-30\n"
            "## [2.0.0] - 24-01-01\n"
            "## [1.5.0] released 2024-01-01\n"
            "## [1.0.0] - 2024-01-01\n"
        )
        self.assertEqual(
            codes(text),
            [(2, "invalid-version"), (3, "invalid-date"), (4, "invalid-date"), (5, "malformed-heading")],
        )
        self.assertEqual(check_changelog(text).versions, ("1.0.0",))

    def test_issues_sorted_and_deterministic(self) -> None:
        text = "## [1.0.0]\n## [2.0.0]\n## [1.0.0]\n## [bad]\n"
        first = check_changelog(text)
        self.assertEqual(first, check_changelog(text))
        self.assertEqual(
            [(i.line, i.code) for i in first.issues],
            [(0, "missing-unreleased"), (2, "version-order"), (3, "duplicate-version"), (4, "invalid-version")],
        )

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(None)  # type: ignore[arg-type]
        for flag in (1, "yes", None):
            with self.subTest(flag=flag), self.assertRaisesRegex(TypeError, "require_unreleased must be a bool"):
                check_changelog("", require_unreleased=flag)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
