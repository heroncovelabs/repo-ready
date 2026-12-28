import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_062 import (
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogIssue,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

GOOD = """# Changelog

## [Unreleased]
### Added
- something

## [1.10.0] - 2024-03-01
## [1.2.0] - 2024-02-01
## [1.0.0] - 2024-01-01
## [1.0.0-rc.1] - 2023-12-01
## [0.1.0] - 2023-01-01
"""


def codes(markdown: str, **kwargs: bool) -> list[tuple[int, str]]:
    return [(i.line, i.code) for i in check_changelog(markdown, **kwargs).issues]


class TestParseSemver(unittest.TestCase):
    def test_full_version(self) -> None:
        self.assertEqual(
            parse_semver("1.2.3-alpha.1+build.5"),
            SemVer(1, 2, 3, ("alpha", "1"), ("build", "5")),
        )

    def test_v_prefix_and_round_trip(self) -> None:
        self.assertEqual(str(parse_semver("v0.0.0")), "0.0.0")
        self.assertEqual(str(parse_semver("10.20.30-rc.1+meta")), "10.20.30-rc.1+meta")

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
        keys = [parse_semver(v).precedence_key() for v in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(
            parse_semver("1.0.0+a").precedence_key(),
            parse_semver("1.0.0+b").precedence_key(),
        )

    def test_invalid_versions(self) -> None:
        for bad in ["", "1", "1.2", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3+", "a.b.c", "1.2.3.4"]:
            with self.subTest(bad=bad), self.assertRaises(ChangelogGuardError) as ctx:
                parse_semver(bad)
            self.assertEqual(str(ctx.exception), f"invalid semantic version: {bad!r}")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ChangelogGuardError, ValueError))

    def test_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "version must be a str, not int"):
            parse_semver(1)  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_heading_fields(self) -> None:
        headings = parse_headings("## [Unreleased]\n## [1.0.0] - 2024-01-01\n## 0.9.0\n")
        self.assertEqual(
            headings,
            (
                ChangelogHeading(1, "[Unreleased]", unreleased=True),
                ChangelogHeading(
                    2, "[1.0.0] - 2024-01-01", False, SemVer(1, 0, 0), "2024-01-01"
                ),
                ChangelogHeading(3, "0.9.0", False, SemVer(0, 9, 0), None),
            ),
        )

    def test_unreleased_variants(self) -> None:
        for title in ["[Unreleased]", "Unreleased", "[ unreleased ]", "UNRELEASED"]:
            with self.subTest(title=title):
                (heading,) = parse_headings(f"## {title}\n")
                self.assertTrue(heading.unreleased)

    def test_ignores_non_release_headings_and_other_levels(self) -> None:
        text = "# 1.0.0\n## About\n### [2.0.0] - 2024-01-01\n#### Unreleased\n"
        self.assertEqual(parse_headings(text), ())

    def test_ignores_fenced_code(self) -> None:
        text = "```\n## [9.9.9] - 2024-01-01\n```\n~~~~\n## [Unreleased]\n~~~~\n## [1.0.0]\n"
        self.assertEqual([h.line for h in parse_headings(text)], [7])

    def test_bom_and_closing_hashes(self) -> None:
        (heading,) = parse_headings(chr(0xFEFF) + "## [Unreleased] ##\n")
        self.assertEqual(heading, ChangelogHeading(1, "[Unreleased]", True))

    def test_crlf_line_endings(self) -> None:
        headings = parse_headings("## [Unreleased]\r\n## [1.0.0] - 2024-01-01\r\n")
        self.assertEqual([h.line for h in headings], [1, 2])

    def test_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "markdown must be a str, not bytes"):
            parse_headings(b"## [1.0.0]")  # type: ignore[arg-type]


class TestCheckChangelog(unittest.TestCase):
    def test_valid_changelog(self) -> None:
        report = check_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(
            report.versions, ("1.10.0", "1.2.0", "1.0.0", "1.0.0-rc.1", "0.1.0")
        )

    def test_empty_input_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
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

    def test_unreleased_optional(self) -> None:
        self.assertTrue(check_changelog("", require_unreleased=False).ok)
        self.assertTrue(check_changelog("## [1.0.0]\n", require_unreleased=False).ok)

    def test_unreleased_only(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_duplicate_unreleased(self) -> None:
        report = check_changelog("## [Unreleased]\n## Unreleased\n")
        self.assertEqual(
            report.issues[0].message,
            "line 2: duplicate Unreleased section (first on line 1)",
        )
        self.assertEqual(
            codes("## [Unreleased]\n## Unreleased\n", require_unreleased=False),
            [(2, "duplicate-unreleased")],
        )

    def test_unreleased_after_release(self) -> None:
        report = check_changelog("## [1.0.0] - 2024-01-01\n## [Unreleased]\n")
        self.assertEqual(
            report.issues,
            (
                ChangelogIssue(
                    2,
                    "unreleased-not-first",
                    "line 2: Unreleased section must precede all releases "
                    "(first release on line 1)",
                ),
            ),
        )

    def test_version_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertEqual(
            report.issues,
            (
                ChangelogIssue(
                    3,
                    "version-order",
                    "line 3: version '1.1.0' is newer than '1.0.0' on line 2 "
                    "(releases must be listed newest first)",
                ),
            ),
        )

    def test_prerelease_after_final_is_fine_but_reverse_is_not(self) -> None:
        self.assertEqual(codes("## Unreleased\n## 1.0.0\n## 1.0.0-rc.1\n"), [])
        self.assertEqual(
            codes("## Unreleased\n## 1.0.0-rc.1\n## 1.0.0\n"), [(3, "version-order")]
        )

    def test_numeric_not_lexicographic_order(self) -> None:
        self.assertEqual(codes("## Unreleased\n## 1.10.0\n## 1.9.0\n"), [])
        self.assertEqual(codes("## Unreleased\n## 1.9.0\n## 1.10.0\n"), [(3, "version-order")])

    def test_duplicate_versions(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [1.0.0]\n## [v1.0.0+build]\n"
        report = check_changelog(text)
        self.assertEqual(
            report.issues,
            (
                ChangelogIssue(
                    4,
                    "duplicate-version",
                    "line 4: duplicate version '1.0.0+build' (first on line 3)",
                ),
            ),
        )

    def test_duplicate_reported_once_not_as_order_error(self) -> None:
        text = "## Unreleased\n## 1.0.0\n## 2.0.0\n## 1.0.0\n"
        self.assertEqual(codes(text), [(3, "version-order"), (4, "duplicate-version")])

    def test_malformed_headings(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0] - 2024-01-01\n"
            "## [1.0.0] - 2024-02-30\n"
            "## [0.9.0] 2024-01-01\n"
            "## v0.8.0 - 24-01-01\n"
        )
        report = check_changelog(text)
        self.assertEqual(
            [(i.line, i.code, i.message) for i in report.issues],
            [
                (2, "malformed-heading", "line 2: invalid semantic version '1.0'"),
                (
                    3,
                    "malformed-heading",
                    "line 3: invalid date '2024-02-30' (expected YYYY-MM-DD)",
                ),
                (
                    4,
                    "malformed-heading",
                    "line 4: malformed release heading '[0.9.0] 2024-01-01' "
                    "(expected '## [X.Y.Z] - YYYY-MM-DD')",
                ),
                (
                    5,
                    "malformed-heading",
                    "line 5: invalid date '24-01-01' (expected YYYY-MM-DD)",
                ),
            ],
        )
        self.assertEqual(report.versions, ())
        self.assertEqual(len(report.headings), 5)

    def test_malformed_releases_skipped_for_ordering(self) -> None:
        self.assertEqual(
            codes("## Unreleased\n## 2.0.0\n## 3.0\n## 1.0.0\n"), [(3, "malformed-heading")]
        )

    def test_boundary_dates_and_versions(self) -> None:
        text = "## Unreleased\n## [999999.0.0] - 2024-02-29\n## [0.0.0] - 0001-01-01\n"
        report = check_changelog(text)
        self.assertTrue(report.ok)
        self.assertEqual(report.versions, ("999999.0.0", "0.0.0"))

    def test_issues_sorted_by_line_then_code(self) -> None:
        text = "## [1.0.0]\n## [1.0.0]\n## [Unreleased]\n## [2.0.0]\n## [Unreleased]\n"
        self.assertEqual(
            codes(text),
            [
                (2, "duplicate-version"),
                (3, "unreleased-not-first"),
                (4, "version-order"),
                (5, "duplicate-unreleased"),
            ],
        )

    def test_deterministic(self) -> None:
        text = "## 1.0.0\n## 3.0.0\n## 1.0.0\n## x\n"
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_report_is_frozen(self) -> None:
        report = check_changelog(GOOD)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]

    def test_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(TypeError, "markdown must be a str, not NoneType"):
            check_changelog(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "require_unreleased must be a bool, not int"):
            check_changelog("", require_unreleased=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
