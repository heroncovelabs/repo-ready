import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_032 import (
    GuardReport,
    Heading,
    Issue,
    SemVer,
    check_changelog,
    parse_headings,
    parse_version,
)

VALID = """# Changelog

## [Unreleased]

### Added

- Upcoming.

## [1.2.0] - 2026-01-02

- Feature.

## [1.1.0] - 2025-12-01

- Fix.

## [1.0.0-rc.1] - 2025-01-01

- Initial.
"""


def codes(report: GuardReport) -> list[str]:
    return [issue.code for issue in report.issues]


class TestParseVersion(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        v = parse_version("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())

    def test_parses_prerelease_with_numeric_and_alpha_identifiers(self) -> None:
        self.assertEqual(parse_version("1.0.0-alpha.1").prerelease, ("alpha", 1))

    def test_parses_build_metadata(self) -> None:
        self.assertEqual(parse_version("1.0.0+build.5").build, ("build", "5"))

    def test_zero_components_are_allowed(self) -> None:
        self.assertEqual(str(parse_version("0.0.0")), "0.0.0")

    def test_rejects_leading_zero_in_core(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a valid semantic version"):
            parse_version("01.0.0")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaisesRegex(ValueError, "leading zeros"):
            parse_version("1.0.0-01")

    def test_rejects_leading_v(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a valid semantic version"):
            parse_version("v1.0.0")

    def test_rejects_missing_patch(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.0")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("")

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a str"):
            parse_version(100)  # type: ignore[arg-type]

    def test_str_round_trips(self) -> None:
        for text in ("1.2.3", "1.0.0-rc.1", "2.0.0-alpha.beta.3", "1.0.0+sha.abc"):
            self.assertEqual(str(parse_version(text)), text)


class TestPrecedence(unittest.TestCase):
    def key(self, text: str) -> tuple:
        return parse_version(text).precedence_key()

    def test_major_minor_patch_ordering(self) -> None:
        self.assertLess(self.key("1.0.9"), self.key("1.1.0"))
        self.assertLess(self.key("1.9.9"), self.key("2.0.0"))

    def test_numeric_components_compare_as_integers(self) -> None:
        self.assertLess(self.key("1.2.9"), self.key("1.2.10"))

    def test_prerelease_is_lower_than_release(self) -> None:
        self.assertLess(self.key("1.0.0-rc.1"), self.key("1.0.0"))

    def test_numeric_prerelease_identifiers_compare_as_integers(self) -> None:
        self.assertLess(self.key("1.0.0-rc.2"), self.key("1.0.0-rc.10"))

    def test_numeric_identifiers_sort_below_alphanumeric(self) -> None:
        self.assertLess(self.key("1.0.0-1"), self.key("1.0.0-alpha"))

    def test_shorter_prerelease_prefix_sorts_lower(self) -> None:
        self.assertLess(self.key("1.0.0-alpha"), self.key("1.0.0-alpha.1"))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(self.key("1.0.0+a"), self.key("1.0.0+b"))


class TestParseHeadings(unittest.TestCase):
    def test_empty_text_has_no_headings(self) -> None:
        self.assertEqual(parse_headings(""), [])

    def test_text_without_headings(self) -> None:
        self.assertEqual(parse_headings("just prose\n- item\n"), [])

    def test_finds_unreleased_and_releases_with_line_numbers(self) -> None:
        headings = parse_headings(VALID)
        self.assertEqual([h.line for h in headings], [3, 9, 13, 17])
        self.assertTrue(headings[0].unreleased)
        self.assertIsNone(headings[0].version)
        self.assertEqual(str(headings[1].version), "1.2.0")
        self.assertEqual(headings[1].version_text, "1.2.0")

    def test_unreleased_is_case_insensitive_and_unbracketed(self) -> None:
        headings = parse_headings("## unreleased\n## Unreleased\n")
        self.assertEqual([h.unreleased for h in headings], [True, True])

    def test_ignores_non_release_level_two_headings(self) -> None:
        self.assertEqual(parse_headings("## About\n### Added\n# Changelog\n"), [])

    def test_ignores_headings_inside_fenced_code(self) -> None:
        text = "```md\n## [9.9.9]\n```\n## [1.0.0]\n"
        headings = parse_headings(text)
        self.assertEqual([str(h.version) for h in headings], ["1.0.0"])

    def test_tilde_fence_is_respected(self) -> None:
        text = "~~~\n## [9.9.9]\n~~~\n## [1.0.0]\n"
        self.assertEqual(len(parse_headings(text)), 1)

    def test_malformed_version_heading_is_kept_without_version(self) -> None:
        headings = parse_headings("## [1.0]\n")
        self.assertEqual(len(headings), 1)
        self.assertIsNone(headings[0].version)
        self.assertEqual(headings[0].version_text, "1.0")

    def test_heading_is_immutable(self) -> None:
        heading = parse_headings("## [1.0.0]\n")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            heading.line = 5  # type: ignore[misc]

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a str"):
            parse_headings(None)  # type: ignore[arg-type]

    def test_bytes_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_headings(b"## [1.0.0]\n")  # type: ignore[arg-type]


class TestCheckChangelogHappyPath(unittest.TestCase):
    def test_valid_document_is_ok(self) -> None:
        report = check_changelog(VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual([str(v) for v in report.versions], ["1.2.0", "1.1.0", "1.0.0-rc.1"])

    def test_returns_headings_in_document_order(self) -> None:
        report = check_changelog(VALID)
        self.assertIsInstance(report.headings[0], Heading)
        self.assertEqual(len(report.headings), 4)

    def test_unreleased_only_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_empty_document_reports_missing_unreleased_only(self) -> None:
        report = check_changelog("")
        self.assertEqual(codes(report), ["missing-unreleased"])
        self.assertEqual(report.headings, ())
        self.assertEqual(report.versions, ())

    def test_same_precedence_build_variants_are_duplicates(self) -> None:
        text = "## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n"
        self.assertEqual(codes(check_changelog(text)), ["duplicate-version"])


class TestCheckChangelogUnreleased(unittest.TestCase):
    def test_missing_unreleased_is_reported(self) -> None:
        report = check_changelog("## [1.0.0]\n")
        self.assertEqual(codes(report), ["missing-unreleased"])
        self.assertEqual(report.issues[0].line, 1)

    def test_unreleased_after_release_is_reported(self) -> None:
        report = check_changelog("## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(codes(report), ["unreleased-not-first"])
        self.assertEqual(report.issues[0].line, 2)

    def test_duplicate_unreleased_is_reported_on_later_occurrence(self) -> None:
        report = check_changelog("## [Unreleased]\n## [Unreleased]\n")
        self.assertEqual(codes(report), ["duplicate-unreleased"])
        self.assertEqual(report.issues[0].line, 2)

    def test_unreleased_without_releases_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n### Added\n").ok)


class TestCheckChangelogVersions(unittest.TestCase):
    def test_invalid_version_is_reported_and_skipped_for_ordering(self) -> None:
        report = check_changelog("## [Unreleased]\n## [2.0.0]\n## [banana]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["invalid-version"])
        self.assertEqual(report.issues[0].line, 3)
        self.assertEqual([str(v) for v in report.versions], ["2.0.0", "1.0.0"])

    def test_leading_v_is_invalid(self) -> None:
        report = check_changelog("## [Unreleased]\n## [v1.0.0]\n")
        self.assertEqual(codes(report), ["invalid-version"])

    def test_duplicate_version_reported_on_second_occurrence(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["duplicate-version"])
        self.assertEqual(report.issues[0].line, 3)
        self.assertIn("line 2", report.issues[0].message)

    def test_duplicate_is_not_also_out_of_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [2.0.0]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["out-of-order", "duplicate-version"])

    def test_ascending_order_is_reported(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertEqual(codes(report), ["out-of-order"])
        self.assertEqual(report.issues[0].line, 3)

    def test_numeric_ordering_not_lexical(self) -> None:
        # "1.10.0" is newer than "1.9.0"; listing 1.9.0 first is out of order.
        report = check_changelog("## [Unreleased]\n## [1.9.0]\n## [1.10.0]\n")
        self.assertEqual(codes(report), ["out-of-order"])

    def test_prerelease_after_final_release_is_out_of_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertEqual(report.ok, True)
        report = check_changelog("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["out-of-order"])

    def test_each_out_of_order_pair_is_reported_against_previous(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [2.0.0]\n## [3.0.0]\n")
        self.assertEqual([i.line for i in report.issues], [3, 4])

    def test_issue_messages_name_the_version(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertIn("1.1.0", report.issues[0].message)
        self.assertIn("1.0.0", report.issues[0].message)


class TestCheckChangelogDeterminism(unittest.TestCase):
    def test_issues_sorted_by_line_then_code(self) -> None:
        text = "## [1.0.0]\n## [Unreleased]\n## [banana]\n## [1.0.0]\n"
        report = check_changelog(text)
        keys = [(i.line, i.code, i.message) for i in report.issues]
        self.assertEqual(keys, sorted(keys))

    def test_repeated_calls_give_identical_reports(self) -> None:
        self.assertEqual(check_changelog(VALID), check_changelog(VALID))

    def test_report_is_immutable(self) -> None:
        report = check_changelog(VALID)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]

    def test_issue_fields(self) -> None:
        issue = check_changelog("").issues[0]
        self.assertIsInstance(issue, Issue)
        self.assertEqual(issue.code, "missing-unreleased")
        self.assertEqual(issue.line, 1)
        self.assertTrue(issue.message)

    def test_semver_type_is_public(self) -> None:
        self.assertIsInstance(parse_version("1.0.0"), SemVer)

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a str"):
            check_changelog(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
