import unittest

from repo_ready.d28a_changelog_guard_182 import (
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogIssue,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

VALID = """# Changelog

## [Unreleased]
### Added
- something

## [1.2.0] - 2024-03-01
## [1.2.0-rc.1] - 2024-02-01
## 1.1.0
## [v1.0.0] - 2023-12-31
"""


def codes(text: str, **kwargs: bool) -> list[str]:
    return [issue.code for issue in check_changelog(text, **kwargs).issues]


class TestParseSemver(unittest.TestCase):
    def test_full_version(self) -> None:
        self.assertEqual(
            parse_semver("1.2.3-alpha.1+build.5"),
            SemVer(1, 2, 3, ("alpha", 1), ("build", "5")),
        )

    def test_leading_v_and_whitespace(self) -> None:
        self.assertEqual(parse_semver(" v0.0.0 "), SemVer(0, 0, 0))

    def test_str_round_trip(self) -> None:
        for text in ("0.1.0", "1.0.0-rc.1", "2.0.0+sha.abc", "1.0.0-x.7+b"):
            self.assertEqual(str(parse_semver(text)), text)

    def test_invalid_versions(self) -> None:
        for text in ("", "1", "1.2", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3+", "abc"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ChangelogGuardError, "invalid semantic version"):
                    parse_semver(text)

    def test_non_str_rejected(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "must be a str, got int"):
            parse_semver(123)  # type: ignore[arg-type]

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
        keys = [parse_semver(text).precedence_key for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(
            parse_semver("1.0.0+a").precedence_key,
            parse_semver("1.0.0+b").precedence_key,
        )


class TestParseHeadings(unittest.TestCase):
    def test_happy_path(self) -> None:
        headings = parse_headings(VALID)
        self.assertEqual([h.line for h in headings], [3, 7, 8, 9, 10])
        self.assertEqual(
            headings[0], ChangelogHeading(3, "[Unreleased]", True, None, None)
        )
        self.assertEqual(headings[1].version, SemVer(1, 2, 0))
        self.assertEqual(headings[1].date, "2024-03-01")
        self.assertEqual(headings[3].version, SemVer(1, 1, 0))
        self.assertIsNone(headings[3].date)

    def test_empty_input(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_ignores_non_release_and_fenced_headings(self) -> None:
        text = "## About\n# 1.0.0\n### 1.0.0\n```\n## [9.9.9]\n```\n~~~~\n## 8.0.0\n~~~~\n"
        self.assertEqual(parse_headings(text), ())

    def test_skips_malformed_headings(self) -> None:
        self.assertEqual(parse_headings("## [1.0] - 2024-01-01\n"), ())

    def test_bom_and_crlf(self) -> None:
        bom = chr(0xFEFF)
        headings = parse_headings(bom + "## [Unreleased]\r\n## [1.0.0] - 2024-01-01\r\n")
        self.assertEqual([h.line for h in headings], [1, 2])
        self.assertTrue(headings[0].unreleased)

    def test_unreleased_case_insensitive(self) -> None:
        self.assertTrue(parse_headings("## [unreleased]\n")[0].unreleased)

    def test_non_str_rejected(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "must be a str, got bytes"):
            parse_headings(b"## [1.0.0]")  # type: ignore[arg-type]


class TestCheckChangelog(unittest.TestCase):
    def test_valid_document(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.headings), 5)

    def test_empty_input_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues,
            (ChangelogIssue(0, "missing-unreleased", "no '## [Unreleased]' section found"),),
        )

    def test_unreleased_optional(self) -> None:
        self.assertTrue(check_changelog("", require_unreleased=False).ok)
        self.assertTrue(
            check_changelog("## [1.0.0] - 2024-01-01\n", require_unreleased=False).ok
        )

    def test_unreleased_must_be_first(self) -> None:
        text = "## [1.0.0] - 2024-01-01\n## [Unreleased]\n"
        self.assertEqual(codes(text), ["unreleased-not-first"])

    def test_duplicate_unreleased(self) -> None:
        issues = check_changelog("## [Unreleased]\n## [Unreleased]\n").issues
        self.assertEqual([(i.line, i.code) for i in issues], [(2, "duplicate-unreleased")])
        self.assertIn("line 1", issues[0].message)

    def test_duplicate_version(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2024-01-02\n## [1.0.0+build] - 2024-01-01\n"
        issues = check_changelog(text).issues
        self.assertEqual([(i.line, i.code) for i in issues], [(3, "duplicate-version")])
        self.assertEqual(
            str(issues[0]),
            "line 3: duplicate-version: version 1.0.0+build already listed on line 2",
        )

    def test_out_of_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n## [0.9.0]\n"
        issues = check_changelog(text).issues
        self.assertEqual([(i.line, i.code) for i in issues], [(3, "out-of-order")])
        self.assertEqual(
            issues[0].message, "version 1.1.0 must be lower than 1.0.0 on line 2"
        )

    def test_prerelease_after_final_is_ordered(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n## [2.0.0]\n## [2.0.0-rc.1]\n").ok)
        self.assertEqual(
            codes("## [Unreleased]\n## [2.0.0-rc.1]\n## [2.0.0]\n"), ["out-of-order"]
        )

    def test_malformed_records(self) -> None:
        text = (
            "## [Unreleased] - 2024-01-01\n"
            "## [1.0] - 2024-01-01\n"
            "## [1.0.0] - 2024-02-30\n"
            "## [0.9.0] - 20240101\n"
            "## 0.8.0 extra words\n"
        )
        issues = check_changelog(text).issues
        self.assertEqual(
            [(i.line, i.code) for i in issues],
            [
                (0, "missing-unreleased"),
                (1, "malformed-heading"),
                (2, "invalid-version"),
                (3, "invalid-date"),
                (4, "invalid-date"),
                (5, "malformed-heading"),
            ],
        )
        self.assertEqual(check_changelog(text).headings, ())

    def test_issues_sorted_deterministically(self) -> None:
        text = "## [1.0.0]\n## [1.0.0]\n## [Unreleased]\n## [Unreleased]\n## [2.0.0]\n"
        first = check_changelog(text)
        self.assertEqual(first, check_changelog(text))
        self.assertEqual(
            [(i.line, i.code) for i in first.issues],
            [
                (2, "duplicate-version"),
                (3, "unreleased-not-first"),
                (4, "duplicate-unreleased"),
                (5, "out-of-order"),
            ],
        )

    def test_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "changelog text must be a str"):
            check_changelog(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ChangelogGuardError, "require_unreleased must be a bool"):
            check_changelog("", require_unreleased=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
