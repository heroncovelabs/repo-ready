import unittest

from repo_ready.d28a_changelog_guard_092 import (
    ISSUE_DUPLICATE_VERSION,
    ISSUE_INVALID_DATE,
    ISSUE_INVALID_VERSION,
    ISSUE_MISSING_DATE,
    ISSUE_ORDER,
    ISSUE_UNRELEASED_MISSING,
    ISSUE_UNRELEASED_NOT_FIRST,
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogReport,
    SemVer,
    check_changelog,
    compare_semver,
    parse_headings,
    parse_semver,
)

GOOD = """# Changelog

## [Unreleased]

## [1.2.0] - 2024-03-01
### Added
- thing

## [1.1.0] - 2024-02-01

## [1.0.0] - 2024-01-01
"""


def codes(report: ChangelogReport):
    return [i.code for i in report.issues]


class TestParseSemver(unittest.TestCase):
    def test_parses_core_only(self):
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_parses_prerelease_and_build(self):
        v = parse_semver("2.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "2.0.0-rc.1+build.5")

    def test_zero_components_are_valid(self):
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_large_numbers_are_ints(self):
        self.assertEqual(parse_semver("10.20.300").patch, 300)

    def test_rejects_leading_v(self):
        with self.assertRaises(ChangelogGuardError):
            parse_semver("v1.0.0")

    def test_rejects_leading_zero_component(self):
        with self.assertRaises(ChangelogGuardError):
            parse_semver("01.0.0")

    def test_rejects_leading_zero_numeric_prerelease(self):
        with self.assertRaises(ChangelogGuardError) as ctx:
            parse_semver("1.0.0-01")
        self.assertIn("leading zero", str(ctx.exception))

    def test_allows_zero_numeric_prerelease(self):
        self.assertEqual(parse_semver("1.0.0-0").prerelease, ("0",))

    def test_rejects_missing_component(self):
        with self.assertRaises(ChangelogGuardError):
            parse_semver("1.2")

    def test_rejects_empty_string(self):
        with self.assertRaises(ChangelogGuardError):
            parse_semver("")

    def test_rejects_empty_prerelease_identifier(self):
        with self.assertRaises(ChangelogGuardError):
            parse_semver("1.0.0-alpha..1")

    def test_error_message_names_input(self):
        with self.assertRaises(ChangelogGuardError) as ctx:
            parse_semver("nope")
        self.assertIn("'nope'", str(ctx.exception))

    def test_non_str_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_semver(1)  # type: ignore[arg-type]

    def test_none_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_semver(None)  # type: ignore[arg-type]

    def test_guard_error_is_value_error(self):
        self.assertTrue(issubclass(ChangelogGuardError, ValueError))


class TestCompareSemver(unittest.TestCase):
    def cmp(self, a, b):
        return compare_semver(parse_semver(a), parse_semver(b))

    def test_major_minor_patch_ordering(self):
        self.assertEqual(self.cmp("2.0.0", "1.9.9"), 1)
        self.assertEqual(self.cmp("1.2.0", "1.10.0"), -1)
        self.assertEqual(self.cmp("1.0.2", "1.0.10"), -1)

    def test_equal_versions(self):
        self.assertEqual(self.cmp("1.0.0", "1.0.0"), 0)

    def test_release_above_its_prerelease(self):
        self.assertEqual(self.cmp("1.0.0", "1.0.0-rc.1"), 1)

    def test_prerelease_below_release_of_same_core(self):
        self.assertEqual(self.cmp("1.0.0-alpha", "1.0.0"), -1)

    def test_numeric_prerelease_compared_as_int(self):
        self.assertEqual(self.cmp("1.0.0-rc.2", "1.0.0-rc.10"), -1)

    def test_numeric_identifiers_below_alphanumeric(self):
        self.assertEqual(self.cmp("1.0.0-1", "1.0.0-alpha"), -1)

    def test_alphanumeric_lexical_order(self):
        self.assertEqual(self.cmp("1.0.0-alpha", "1.0.0-beta"), -1)

    def test_shorter_prerelease_set_is_lower(self):
        self.assertEqual(self.cmp("1.0.0-alpha", "1.0.0-alpha.1"), -1)

    def test_build_metadata_ignored(self):
        self.assertEqual(self.cmp("1.0.0+a", "1.0.0+b"), 0)

    def test_non_semver_arguments_rejected(self):
        with self.assertRaises(TypeError):
            compare_semver("1.0.0", SemVer(1, 0, 0))  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_empty_text_has_no_headings(self):
        self.assertEqual(parse_headings(""), ())

    def test_document_order_and_line_numbers(self):
        hs = parse_headings(GOOD)
        self.assertEqual([h.line_number for h in hs], [3, 5, 9, 11])
        self.assertEqual(
            [h.raw_version for h in hs if not h.is_unreleased], ["1.2.0", "1.1.0", "1.0.0"]
        )

    def test_unreleased_detected_case_insensitively(self):
        hs = parse_headings("## [unreleased]\n## UNRELEASED\n")
        self.assertTrue(all(h.is_unreleased for h in hs))
        self.assertEqual(len(hs), 2)

    def test_unversioned_level_two_headings_ignored(self):
        self.assertEqual(parse_headings("## About\n## Added\n"), ())

    def test_level_three_headings_ignored(self):
        self.assertEqual(parse_headings("### 1.0.0 - 2024-01-01\n"), ())

    def test_fenced_code_block_headings_ignored(self):
        text = "```md\n## [9.9.9] - 2024-01-01\n```\n~~~\n## [Unreleased]\n~~~\n"
        self.assertEqual(parse_headings(text), ())

    def test_fence_closes_only_with_matching_marker(self):
        text = "````\n```\n## [9.9.9]\n````\n## [1.0.0] - 2024-01-01\n"
        hs = parse_headings(text)
        self.assertEqual([h.raw_version for h in hs], ["1.0.0"])

    def test_v_prefix_stripped_from_version(self):
        h = parse_headings("## [v1.0.0] - 2024-01-01\n")[0]
        self.assertEqual(h.version, SemVer(1, 0, 0))
        self.assertEqual(h.raw_version, "v1.0.0")

    def test_bare_version_without_brackets(self):
        h = parse_headings("## 1.0.0 - 2024-01-01\n")[0]
        self.assertEqual(h.version, SemVer(1, 0, 0))
        self.assertEqual(h.date, "2024-01-01")

    def test_closing_hashes_removed(self):
        h = parse_headings("## [1.0.0] - 2024-01-01 ##\n")[0]
        self.assertEqual(h.date, "2024-01-01")

    def test_indented_heading_accepted_up_to_three_spaces(self):
        self.assertEqual(len(parse_headings("   ## [1.0.0] - 2024-01-01\n")), 1)
        self.assertEqual(parse_headings("    ## [1.0.0] - 2024-01-01\n"), ())

    def test_crlf_line_endings(self):
        hs = parse_headings("## [Unreleased]\r\n## [1.0.0] - 2024-01-01\r\n")
        self.assertEqual([h.line_number for h in hs], [1, 2])

    def test_invalid_version_kept_with_none_version(self):
        h = parse_headings("## [1.0] - 2024-01-01\n")[0]
        self.assertIsNone(h.version)
        self.assertEqual(h.raw_version, "1.0")

    def test_missing_date_is_none(self):
        h = parse_headings("## [1.0.0]\n")[0]
        self.assertIsNone(h.date)

    def test_non_str_rejected(self):
        with self.assertRaises(TypeError):
            parse_headings(None)  # type: ignore[arg-type]

    def test_heading_dataclass_is_frozen(self):
        h = ChangelogHeading(1, "x", True)
        with self.assertRaises(AttributeError):
            h.line_number = 2  # type: ignore[misc]


class TestCheckChangelog(unittest.TestCase):
    def test_good_document_is_ok(self):
        report = check_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())

    def test_empty_document_reports_missing_unreleased(self):
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), [ISSUE_UNRELEASED_MISSING])
        self.assertEqual(report.issues[0].line_number, 0)
        self.assertEqual(report.headings, ())

    def test_missing_unreleased_detected(self):
        report = check_changelog("## [1.0.0] - 2024-01-01\n")
        self.assertIn(ISSUE_UNRELEASED_MISSING, codes(report))

    def test_unreleased_after_release_detected(self):
        text = "## [1.0.0] - 2024-01-01\n## [Unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [ISSUE_UNRELEASED_NOT_FIRST])
        self.assertEqual(report.issues[0].line_number, 2)

    def test_unreleased_alone_is_ok(self):
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_invalid_version_reported(self):
        report = check_changelog("## [Unreleased]\n## [1.0] - 2024-01-01\n")
        self.assertEqual(codes(report), [ISSUE_INVALID_VERSION])
        self.assertEqual(report.issues[0].line_number, 2)

    def test_missing_date_reported(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n")
        self.assertEqual(codes(report), [ISSUE_MISSING_DATE])

    def test_impossible_calendar_date_reported(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0] - 2024-02-30\n")
        self.assertEqual(codes(report), [ISSUE_INVALID_DATE])

    def test_malformed_date_reported(self):
        report = check_changelog("## [Unreleased]\n## [1.0.0] - 2024/01/01\n")
        self.assertEqual(codes(report), [ISSUE_INVALID_DATE])

    def test_leap_day_accepted(self):
        self.assertTrue(
            check_changelog("## [Unreleased]\n## [1.0.0] - 2024-02-29\n").ok
        )

    def test_ascending_order_reported(self):
        text = "## [Unreleased]\n## [1.0.0] - 2024-01-01\n## [1.1.0] - 2024-02-01\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [ISSUE_ORDER])
        self.assertEqual(report.issues[0].line_number, 3)

    def test_prerelease_listed_above_release_reported(self):
        text = "## [Unreleased]\n## [1.0.0-rc.1] - 2024-01-01\n## [1.0.0] - 2024-01-01\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [ISSUE_ORDER])
        self.assertEqual(report.issues[0].line_number, 3)

    def test_release_above_its_prerelease_is_ok(self):
        text = "## [Unreleased]\n## [1.0.0] - 2024-01-01\n## [1.0.0-rc.1] - 2023-12-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_duplicate_version_reported(self):
        text = "## [Unreleased]\n## [1.0.0] - 2024-01-02\n## [1.0.0] - 2024-01-01\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), [ISSUE_DUPLICATE_VERSION])
        self.assertIn("line 2", report.issues[0].message)
        self.assertEqual(report.issues[0].line_number, 3)

    def test_duplicate_ignoring_build_metadata(self):
        text = "## [Unreleased]\n## [1.0.0+a] - 2024-01-02\n## [1.0.0+b] - 2024-01-01\n"
        self.assertEqual(codes(check_changelog(text)), [ISSUE_DUPLICATE_VERSION])

    def test_non_adjacent_duplicate_also_breaks_order(self):
        text = (
            "## [Unreleased]\n## [2.0.0] - 2024-01-01\n"
            "## [1.0.0] - 2024-01-01\n## [2.0.0] - 2024-01-01\n"
        )
        self.assertEqual(
            codes(check_changelog(text)), [ISSUE_DUPLICATE_VERSION, ISSUE_ORDER]
        )

    def test_issues_sorted_by_line_then_code(self):
        text = "## [1.0.0]\n## [1.0] - 2024-01-01\n"
        report = check_changelog(text)
        lines = [i.line_number for i in report.issues]
        self.assertEqual(lines, sorted(lines))
        self.assertEqual(report, check_changelog(text))

    def test_deterministic_repeated_runs(self):
        self.assertEqual(check_changelog(GOOD), check_changelog(GOOD))

    def test_fenced_bad_release_ignored(self):
        text = "## [Unreleased]\n```\n## [0.0.1]\n```\n## [1.0.0] - 2024-01-01\n"
        self.assertTrue(check_changelog(text).ok)

    def test_non_str_rejected(self):
        with self.assertRaises(TypeError):
            check_changelog(b"## [Unreleased]")  # type: ignore[arg-type]

    def test_report_ok_property_false_when_issues(self):
        self.assertFalse(ChangelogReport(issues=(check_changelog("").issues[0],)).ok)


if __name__ == "__main__":
    unittest.main()
