"""Unit tests for repo_ready.d28a_changelog_guard_132 (variant d28a-132)."""

import unittest

from repo_ready.d28a_changelog_guard_132 import (
    ISSUE_CODES,
    ChangelogGuardError,
    ChangelogHeading,
    ChangelogIssue,
    ChangelogReport,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

GOOD = """\
# Changelog

## [Unreleased]

## [2.0.0] - 2024-03-01
### Added
- thing

## [1.10.0] - 2024-02-01

## [1.9.0] - 2024-01-01
"""


def codes(report: ChangelogReport) -> list[str]:
    return [i.code for i in report.issues]


class TestParseSemver(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_prerelease_and_build_are_split(self) -> None:
        v = parse_semver("1.0.0-alpha.1+build.5")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-alpha.1+build.5")

    def test_zero_components_are_allowed(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_leading_zero_is_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            parse_semver("01.2.3")

    def test_leading_zero_prerelease_numeric_is_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            parse_semver("1.0.0-01")

    def test_missing_component_is_rejected(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "not a semantic version"):
            parse_semver("1.2")

    def test_empty_string_is_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            parse_semver("")

    def test_leading_v_is_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            parse_semver("v1.2.3")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver(123)  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def ordered(self, *texts: str) -> list[str]:
        return [str(v) for v in sorted((parse_semver(t) for t in texts), key=SemVer.precedence_key)]

    def test_numeric_components_compare_as_integers(self) -> None:
        self.assertEqual(self.ordered("1.10.0", "1.9.0"), ["1.9.0", "1.10.0"])

    def test_release_outranks_its_prerelease(self) -> None:
        self.assertEqual(self.ordered("1.0.0", "1.0.0-rc.1"), ["1.0.0-rc.1", "1.0.0"])

    def test_spec_example_prerelease_ordering(self) -> None:
        self.assertEqual(
            self.ordered("1.0.0", "1.0.0-rc.1", "1.0.0-beta.11", "1.0.0-beta.2",
                         "1.0.0-beta", "1.0.0-alpha.beta", "1.0.0-alpha.1", "1.0.0-alpha"),
            ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
             "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"],
        )

    def test_numeric_identifier_ranks_below_alphanumeric(self) -> None:
        self.assertEqual(self.ordered("1.0.0-alpha", "1.0.0-1"), ["1.0.0-1", "1.0.0-alpha"])

    def test_build_metadata_ignored_for_precedence(self) -> None:
        a, b = parse_semver("1.0.0+a"), parse_semver("1.0.0+b")
        self.assertEqual(a.precedence_key(), b.precedence_key())


class TestSemVerValidation(unittest.TestCase):
    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer(-1, 0, 0)

    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_non_tuple_prerelease_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_non_str_build_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer(1, 0, 0, build=(1,))  # type: ignore[arg-type]


class TestParseHeadings(unittest.TestCase):
    def test_happy_path_extracts_versions_dates_and_lines(self) -> None:
        headings = parse_headings(GOOD)
        self.assertEqual(
            [(h.line, h.is_unreleased, str(h.version) if h.version else None, h.date) for h in headings],
            [
                (3, True, None, None),
                (5, False, "2.0.0", "2024-03-01"),
                (9, False, "1.10.0", "2024-02-01"),
                (11, False, "1.9.0", "2024-01-01"),
            ],
        )

    def test_unbracketed_and_bracketless_headings(self) -> None:
        headings = parse_headings("## 1.0.0 - 2020-01-01\n## Unreleased\n")
        self.assertEqual([h.is_unreleased for h in headings], [False, True])
        self.assertEqual(str(headings[0].version), "1.0.0")

    def test_unreleased_is_case_insensitive(self) -> None:
        self.assertTrue(parse_headings("## [UNRELEASED]\n")[0].is_unreleased)

    def test_level_one_and_three_headings_are_ignored(self) -> None:
        self.assertEqual(parse_headings("# 1.0.0\n### 2.0.0\n#### x\n"), ())

    def test_fenced_code_block_headings_are_ignored(self) -> None:
        text = "```md\n## [9.9.9]\n```\n~~~\n## [8.8.8]\n~~~\n## [1.0.0]\n"
        self.assertEqual([str(h.version) for h in parse_headings(text)], ["1.0.0"])

    def test_unclosed_fence_hides_rest_of_document(self) -> None:
        self.assertEqual(parse_headings("```\n## [1.0.0]\n"), ())

    def test_fence_closes_only_with_same_character(self) -> None:
        text = "~~~\n```\n## [1.0.0]\n~~~\n## [2.0.0]\n"
        self.assertEqual([str(h.version) for h in parse_headings(text)], ["2.0.0"])

    def test_bom_is_stripped(self) -> None:
        self.assertEqual(len(parse_headings("\ufeff## [Unreleased]\n")), 1)

    def test_crlf_line_numbers(self) -> None:
        headings = parse_headings("## [Unreleased]\r\n\r\n## [1.0.0]\r\n")
        self.assertEqual([h.line for h in headings], [1, 3])

    def test_malformed_version_is_kept_with_none_version(self) -> None:
        headings = parse_headings("## [1.0]\n")
        self.assertEqual(len(headings), 1)
        self.assertIsNone(headings[0].version)
        self.assertFalse(headings[0].is_unreleased)

    def test_trailing_junk_makes_version_invalid(self) -> None:
        self.assertIsNone(parse_headings("## 1.0.0 junk\n")[0].version)

    def test_empty_heading_title(self) -> None:
        headings = parse_headings("##\n")
        self.assertEqual(headings, ())  # "##" alone is not a level-2 heading
        headings = parse_headings("## \n")
        self.assertEqual(len(headings), 1)
        self.assertIsNone(headings[0].version)

    def test_empty_text_has_no_headings(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_headings(None)  # type: ignore[arg-type]


class TestHeadingAndIssueValidation(unittest.TestCase):
    def test_heading_line_must_be_positive(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            ChangelogHeading(0, "x", None, None, True)

    def test_heading_line_bool_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            ChangelogHeading(True, "x", None, None, True)  # type: ignore[arg-type]

    def test_unreleased_cannot_have_version(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "Unreleased"):
            ChangelogHeading(1, "x", SemVer(1, 0, 0), None, True)

    def test_issue_unknown_code_rejected(self) -> None:
        with self.assertRaisesRegex(ChangelogGuardError, "unknown issue code"):
            ChangelogIssue("bogus", 1, "m")

    def test_issue_negative_line_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            ChangelogIssue("out-of-order", -1, "m")

    def test_issue_empty_message_rejected(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            ChangelogIssue("out-of-order", 1, "")

    def test_issue_codes_are_the_documented_set(self) -> None:
        self.assertEqual(
            ISSUE_CODES,
            frozenset({"missing-unreleased", "duplicate-unreleased", "unreleased-not-first",
                       "invalid-version", "duplicate-version", "out-of-order"}),
        )


class TestCheckChangelogHappyPaths(unittest.TestCase):
    def test_good_changelog_is_ok(self) -> None:
        report = check_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertTrue(report.has_unreleased)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.versions, ("2.0.0", "1.10.0", "1.9.0"))

    def test_release_listed_before_its_prerelease_is_ordered(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n").ok)

    def test_prerelease_listed_before_its_release_is_out_of_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n"
        self.assertEqual(codes(check_changelog(text)), ["out-of-order"])

    def test_build_metadata_variants_are_duplicates(self) -> None:
        text = "## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n"
        self.assertEqual(codes(check_changelog(text)), ["duplicate-version"])

    def test_report_versions_keep_document_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [0.1.0]\n"
        self.assertEqual(check_changelog(text).versions, ("1.0.0", "0.1.0"))

    def test_report_exposes_headings(self) -> None:
        report = check_changelog("## [Unreleased]\n")
        self.assertIsInstance(report.headings[0], ChangelogHeading)
        self.assertIsInstance(report, ChangelogReport)


class TestCheckChangelogEdgeCases(unittest.TestCase):
    def test_empty_text_reports_missing_unreleased_only(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertFalse(report.has_unreleased)
        self.assertEqual(codes(report), ["missing-unreleased"])
        self.assertEqual(report.issues[0].line, 0)

    def test_whitespace_only_text_is_missing_unreleased(self) -> None:
        self.assertEqual(codes(check_changelog("\n \n\t\n")), ["missing-unreleased"])

    def test_missing_unreleased_detected(self) -> None:
        self.assertEqual(codes(check_changelog("## [1.0.0]\n")), ["missing-unreleased"])

    def test_duplicate_unreleased_reports_each_extra(self) -> None:
        text = "## [Unreleased]\n## [Unreleased]\n## [unreleased]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), ["duplicate-unreleased", "duplicate-unreleased"])
        self.assertEqual([i.line for i in report.issues], [2, 3])

    def test_unreleased_after_release_is_flagged(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n"
        self.assertEqual(codes(check_changelog(text)), ["unreleased-not-first"])

    def test_unreleased_only_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_invalid_version_reported_and_skipped_for_ordering(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [oops]\n## [1.5.0]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), ["invalid-version"])
        self.assertEqual(report.issues[0].line, 3)
        self.assertEqual(report.versions, ("2.0.0", "1.5.0"))

    def test_invalid_version_message_includes_title(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0]\n")
        self.assertIn("'[1.0]'", report.issues[0].message)

    def test_equal_versions_are_duplicate_not_out_of_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n"
        self.assertEqual(codes(check_changelog(text)), ["duplicate-version"])

    def test_duplicate_message_names_earlier_line(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n"
        self.assertIn("line 2", check_changelog(text).issues[0].message)

    def test_out_of_order_detected(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n"
        report = check_changelog(text)
        self.assertEqual(codes(report), ["out-of-order"])
        self.assertEqual(report.issues[0].line, 3)

    def test_out_of_order_compares_numerically_not_lexically(self) -> None:
        text = "## [Unreleased]\n## [1.9.0]\n## [1.10.0]\n"
        self.assertEqual(codes(check_changelog(text)), ["out-of-order"])

    def test_out_of_order_uses_previous_valid_release(self) -> None:
        text = "## [Unreleased]\n## [3.0.0]\n## [bad]\n## [2.0.0]\n"
        self.assertEqual(codes(check_changelog(text)), ["invalid-version"])

    def test_fenced_releases_do_not_affect_checks(self) -> None:
        text = "## [Unreleased]\n## [1.0.0]\n```\n## [0.0.1]\n## [1.0.0]\n```\n"
        self.assertTrue(check_changelog(text).ok)

    def test_zero_version_boundary(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n## [0.0.0]\n").ok)

    def test_large_numeric_boundary(self) -> None:
        big = 10**30
        text = f"## [Unreleased]\n## [{big}.0.0]\n## [{big - 1}.9.9]\n"
        self.assertTrue(check_changelog(text).ok)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(b"## [Unreleased]\n")  # type: ignore[arg-type]


class TestDeterministicOrdering(unittest.TestCase):
    def test_issues_sorted_by_line_then_code(self) -> None:
        text = "## [1.0.0]\n## [0.5.0]\n## [1.0.0]\n## [Unreleased]\n## [Unreleased]\n"
        report = check_changelog(text)
        keys = [(i.line, i.code) for i in report.issues]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(keys[0], (3, "duplicate-version"))

    def test_repeated_runs_are_identical(self) -> None:
        text = "## [1.0.0]\n## [bad]\n## [1.0.0]\n## [Unreleased]\n"
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_missing_unreleased_sorts_first(self) -> None:
        report = check_changelog("## [bad]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(report.issues[0].code, "missing-unreleased")


class TestNoSideEffects(unittest.TestCase):
    def test_input_string_is_not_modified_and_result_is_immutable(self) -> None:
        text = GOOD
        report = check_changelog(text)
        self.assertEqual(text, GOOD)
        with self.assertRaises(AttributeError):
            report.issues = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
