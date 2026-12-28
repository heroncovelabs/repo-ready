import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_072 import (
    ISSUE_DUPLICATE_VERSION,
    ISSUE_INVALID_VERSION,
    ISSUE_MISSING_UNRELEASED,
    ISSUE_OUT_OF_ORDER,
    ISSUE_UNRELEASED_NOT_FIRST,
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogIssue,
    GuardReport,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

GOOD = """\
# Changelog

## [Unreleased]

## [1.2.0] - 2024-02-01
### Added
- thing

## [1.1.0] - 2024-01-01

## [1.0.0] - 2023-12-01
"""


def codes(report: GuardReport) -> list[str]:
    return [issue.code for issue in report.issues]


class TestParseSemver(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_parses_prerelease_and_build(self) -> None:
        v = parse_semver("2.0.0-rc.1.beta+build.5")
        self.assertEqual(v.prerelease, ("rc", 1, "beta"))
        self.assertEqual(v.build, "build.5")
        self.assertEqual(str(v), "2.0.0-rc.1.beta+build.5")

    def test_zero_is_allowed_but_leading_zero_is_not(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))
        with self.assertRaises(ChangelogGuardError):
            parse_semver("01.0.0")

    def test_rejects_malformed_strings(self) -> None:
        for bad in ["", "1.2", "v1.2.3", "1.2.3.4", "1.2.3-", "1.2.3-01", "a.b.c", " 1.2.3"]:
            with self.subTest(bad=bad), self.assertRaises(ChangelogGuardError):
                parse_semver(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_semver(None)  # type: ignore[arg-type]


class TestSemverPrecedence(unittest.TestCase):
    def test_numeric_components_compare_as_integers(self) -> None:
        self.assertEqual(parse_semver("1.10.0").compare(parse_semver("1.9.0")), 1)

    def test_major_minor_patch_order(self) -> None:
        self.assertEqual(parse_semver("1.0.0").compare(parse_semver("2.0.0")), -1)
        self.assertEqual(parse_semver("1.2.0").compare(parse_semver("1.1.9")), 1)
        self.assertEqual(parse_semver("1.2.3").compare(parse_semver("1.2.3")), 0)

    def test_prerelease_sorts_below_release(self) -> None:
        self.assertEqual(parse_semver("1.0.0-rc.1").compare(parse_semver("1.0.0")), -1)

    def test_prerelease_identifier_rules(self) -> None:
        # numeric < alphanumeric; numeric compared as int; shorter prefix is lower.
        order = ["1.0.0-1", "1.0.0-2", "1.0.0-10", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-beta"]
        for lower, higher in zip(order, order[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(parse_semver(lower).compare(parse_semver(higher)), -1)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(parse_semver("1.0.0+a").compare(parse_semver("1.0.0+b")), 0)

    def test_compare_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver("1.0.0").compare("1.0.0")  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_empty_text_has_no_headings(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_extracts_release_and_unreleased_headings_in_order(self) -> None:
        headings = parse_headings(GOOD)
        self.assertEqual([h.name for h in headings], ["Unreleased", "1.2.0", "1.1.0", "1.0.0"])
        self.assertEqual([h.line for h in headings], [3, 5, 9, 11])
        self.assertTrue(headings[0].is_unreleased)
        self.assertIsNone(headings[0].version)
        self.assertEqual(headings[1].version, SemVer(1, 2, 0))

    def test_level_one_and_level_three_headings_are_ignored(self) -> None:
        self.assertEqual(parse_headings("# 1.0.0\n### 2.0.0\n"), ())

    def test_fenced_code_blocks_are_ignored(self) -> None:
        text = "```md\n## [9.9.9]\n```\n~~~\n## [Unreleased]\n~~~\n## [1.0.0]\n"
        self.assertEqual([h.name for h in parse_headings(text)], ["1.0.0"])

    def test_unclosed_fence_hides_rest_of_document(self) -> None:
        self.assertEqual(parse_headings("```\n## [1.0.0]\n"), ())

    def test_fence_closes_only_with_same_character(self) -> None:
        text = "~~~\n```\n## [1.0.0]\n~~~\n## [2.0.0]\n"
        self.assertEqual([h.name for h in parse_headings(text)], ["2.0.0"])

    def test_bracketed_and_bare_forms_both_parse(self) -> None:
        headings = parse_headings("## [1.0.0] - 2024-01-01\n## 0.9.0 - 2023-01-01\n")
        self.assertEqual([h.version for h in headings], [SemVer(1, 0, 0), SemVer(0, 9, 0)])

    def test_unreleased_is_case_insensitive(self) -> None:
        self.assertTrue(parse_headings("## [UNRELEASED]\n")[0].is_unreleased)

    def test_invalid_version_kept_with_raw_name(self) -> None:
        heading = parse_headings("## [1.2] - 2024-01-01\n")[0]
        self.assertIsNone(heading.version)
        self.assertEqual(heading.name, "1.2")
        self.assertFalse(heading.is_unreleased)

    def test_empty_heading_has_empty_name(self) -> None:
        heading = parse_headings("## \n")[0]
        self.assertEqual(heading.name, "")
        self.assertIsNone(heading.version)

    def test_crlf_and_bom_are_handled(self) -> None:
        headings = parse_headings("\ufeff## [Unreleased]\r\n## [1.0.0]\r\n")
        self.assertEqual([h.line for h in headings], [1, 2])

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"## [1.0.0]", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_headings(bad)  # type: ignore[arg-type]


class TestCheckChangelogHappyPath(unittest.TestCase):
    def test_well_formed_changelog_is_ok(self) -> None:
        report = check_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.headings), 4)

    def test_prerelease_sorts_between_releases(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [2.0.0-rc.1]\n## [1.9.9]\n"
        self.assertTrue(check_changelog(text).ok)

    def test_only_unreleased_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_unreleased_optional_when_not_required(self) -> None:
        self.assertTrue(check_changelog("## [1.0.0]\n", require_unreleased=False).ok)

    def test_issue_and_report_are_frozen(self) -> None:
        report = check_changelog("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]


class TestCheckChangelogEdgeCases(unittest.TestCase):
    def test_empty_input_reports_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), [ISSUE_MISSING_UNRELEASED])
        self.assertEqual(report.issues[0].line, 0)

    def test_empty_input_passes_when_unreleased_not_required(self) -> None:
        self.assertTrue(check_changelog("", require_unreleased=False).ok)

    def test_missing_unreleased_detected(self) -> None:
        report = check_changelog("## [1.0.0]\n")
        self.assertEqual(codes(report), [ISSUE_MISSING_UNRELEASED])

    def test_unreleased_must_be_first(self) -> None:
        report = check_changelog("## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(codes(report), [ISSUE_UNRELEASED_NOT_FIRST])
        self.assertEqual(report.issues[0].line, 2)

    def test_duplicate_unreleased_reported_on_second_occurrence(self) -> None:
        report = check_changelog("## [Unreleased]\n## [Unreleased]\n")
        self.assertEqual(codes(report), [ISSUE_DUPLICATE_VERSION])
        self.assertEqual(report.issues[0].line, 2)

    def test_invalid_version_reported_with_line(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0]\n")
        self.assertEqual(codes(report), [ISSUE_INVALID_VERSION])
        self.assertEqual(report.issues[0].line, 2)
        self.assertIn("'1.0'", report.issues[0].message)

    def test_invalid_version_does_not_break_ordering_of_others(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [bogus]\n## [0.9.0]\n"
        self.assertEqual(codes(check_changelog(text)), [ISSUE_INVALID_VERSION])

    def test_duplicate_version_reported_on_later_heading(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(codes(report), [ISSUE_DUPLICATE_VERSION])
        self.assertEqual(report.issues[0].line, 3)
        self.assertIn("line 2", report.issues[0].message)

    def test_duplicate_detected_by_precedence_ignoring_build(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n")
        self.assertEqual(codes(report), [ISSUE_DUPLICATE_VERSION])

    def test_same_core_prerelease_is_not_duplicate(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertTrue(report.ok)

    def test_out_of_order_detected(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertEqual(codes(report), [ISSUE_OUT_OF_ORDER])
        self.assertEqual(report.issues[0].line, 3)

    def test_numeric_order_not_lexical(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.10.0]\n## [1.9.0]\n")
        self.assertTrue(report.ok)

    def test_prerelease_order_relative_to_release(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertTrue(report.ok)
        report = check_changelog("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n")
        self.assertEqual(codes(report), [ISSUE_OUT_OF_ORDER])

    def test_issues_are_sorted_deterministically(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## [1.0]\n## [1.0.0]\n"
        first = check_changelog(text)
        second = check_changelog(text)
        self.assertEqual(first, second)
        keys = [(i.line, i.code, i.message) for i in first.issues]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            codes(first),
            [ISSUE_UNRELEASED_NOT_FIRST, ISSUE_INVALID_VERSION, ISSUE_DUPLICATE_VERSION],
        )

    def test_fenced_duplicate_is_not_reported(self) -> None:
        text = "## [Unreleased]\n```\n## [1.0.0]\n## [1.0.0]\n```\n## [1.0.0]\n"
        self.assertTrue(check_changelog(text).ok)


class TestInvalidInputs(unittest.TestCase):
    def test_non_string_text_rejected(self) -> None:
        for bad in (None, 42, ["## [Unreleased]"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                check_changelog(bad)  # type: ignore[arg-type]

    def test_non_bool_flag_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog("", require_unreleased=1)  # type: ignore[arg-type]

    def test_unknown_issue_code_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            ChangelogIssue("made-up", "x")

    def test_heading_and_issue_values(self) -> None:
        heading = ChangelogHeading(1, "Unreleased", True, None)
        self.assertEqual(heading.line, 1)
        issue = ChangelogIssue(ISSUE_OUT_OF_ORDER, "msg", 4)
        self.assertEqual((issue.code, issue.message, issue.line), (ISSUE_OUT_OF_ORDER, "msg", 4))
        self.assertEqual(ChangelogIssue(ISSUE_MISSING_UNRELEASED, "m").line, 0)


if __name__ == "__main__":
    unittest.main()
