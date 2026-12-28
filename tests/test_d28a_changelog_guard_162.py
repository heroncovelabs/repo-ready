import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_162 import (
    ChangelogFinding,
    ChangelogGuardReport,
    Heading,
    SemVer,
    check_changelog,
    compare_semver,
    parse_headings,
    parse_semver,
)

GOOD = """# Changelog

## [Unreleased]

## [2.0.0] - 2024-02-01
### Added
- thing

## [1.10.0] - 2024-01-10

## [1.9.0] - 2023-12-01
"""


def codes(report: ChangelogGuardReport) -> list[str]:
    return [f.code for f in report.findings]


class ParseSemverTests(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        v = parse_semver("1.0.0-alpha.1+build.5")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-alpha.1+build.5")

    def test_zero_boundary_accepted(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("01.0.0")

    def test_missing_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.2")

    def test_v_prefix_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("v1.2.3")

    def test_whitespace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver(" 1.2.3")
        with self.assertRaises(ValueError):
            parse_semver("1.2.3\n")

    def test_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("")

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_semver(None)  # type: ignore[arg-type]


class CompareSemverTests(unittest.TestCase):
    def cmp(self, a: str, b: str) -> int:
        return compare_semver(parse_semver(a), parse_semver(b))

    def test_major_minor_patch_ordering(self) -> None:
        self.assertEqual(self.cmp("1.0.0", "2.0.0"), -1)
        self.assertEqual(self.cmp("1.10.0", "1.9.0"), 1)
        self.assertEqual(self.cmp("1.0.10", "1.0.9"), 1)

    def test_equal(self) -> None:
        self.assertEqual(self.cmp("1.0.0", "1.0.0"), 0)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(self.cmp("1.0.0+a", "1.0.0+b"), 0)

    def test_prerelease_lower_than_release(self) -> None:
        self.assertEqual(self.cmp("1.0.0-rc.1", "1.0.0"), -1)

    def test_numeric_prerelease_identifiers_compare_numerically(self) -> None:
        self.assertEqual(self.cmp("1.0.0-alpha.2", "1.0.0-alpha.10"), -1)

    def test_numeric_lower_than_alphanumeric(self) -> None:
        self.assertEqual(self.cmp("1.0.0-1", "1.0.0-alpha"), -1)

    def test_shorter_prerelease_prefix_lower(self) -> None:
        self.assertEqual(self.cmp("1.0.0-alpha", "1.0.0-alpha.1"), -1)

    def test_non_semver_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_semver("1.0.0", SemVer(1, 0, 0))  # type: ignore[arg-type]


class ParseHeadingsTests(unittest.TestCase):
    def test_empty_document(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_good_document_headings_in_order(self) -> None:
        headings = parse_headings(GOOD)
        self.assertEqual([h.line for h in headings], [3, 5, 9, 11])
        self.assertTrue(headings[0].unreleased)
        self.assertIsNone(headings[0].version)
        self.assertEqual(headings[1].version, SemVer(2, 0, 0))
        self.assertEqual(headings[1].version_text, "2.0.0")

    def test_unbracketed_version(self) -> None:
        (h,) = parse_headings("## 1.2.3 - 2024-01-01\n")
        self.assertEqual(h.version, SemVer(1, 2, 3))

    def test_unreleased_case_insensitive_and_bare(self) -> None:
        (h,) = parse_headings("## unreleased\n")
        self.assertTrue(h.unreleased)

    def test_level_one_and_three_headings_ignored(self) -> None:
        self.assertEqual(parse_headings("# Changelog\n### Added\n#### Fixed\n"), ())

    def test_other_level_two_heading_is_malformed_release(self) -> None:
        (h,) = parse_headings("## About\n")
        self.assertIsNone(h.version)
        self.assertFalse(h.unreleased)

    def test_fenced_code_block_ignored(self) -> None:
        text = "```md\n## [9.9.9]\n```\n## [1.0.0]\n"
        headings = parse_headings(text)
        self.assertEqual([h.version_text for h in headings], ["1.0.0"])

    def test_tilde_fence_ignored(self) -> None:
        text = "~~~\n## [9.9.9]\n~~~\n## [1.0.0]\n"
        self.assertEqual(len(parse_headings(text)), 1)

    def test_unclosed_fence_hides_rest(self) -> None:
        self.assertEqual(parse_headings("```\n## [1.0.0]\n"), ())

    def test_crlf_line_endings(self) -> None:
        headings = parse_headings("## [Unreleased]\r\n## [1.0.0]\r\n")
        self.assertEqual([h.line for h in headings], [1, 2])

    def test_bom_on_first_line(self) -> None:
        headings = parse_headings("\ufeff## [Unreleased]\n")
        self.assertTrue(headings[0].unreleased)

    def test_malformed_version_has_none(self) -> None:
        (h,) = parse_headings("## [v1.0]\n")
        self.assertIsNone(h.version)
        self.assertEqual(h.version_text, "v1.0")

    def test_empty_bracket_has_empty_token(self) -> None:
        (h,) = parse_headings("## []\n")
        self.assertEqual(h.version_text, "")
        self.assertIsNone(h.version)

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_headings(b"## [1.0.0]")  # type: ignore[arg-type]

    def test_heading_is_frozen(self) -> None:
        (h,) = parse_headings("## [1.0.0]\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            h.line = 5  # type: ignore[misc]


class CheckChangelogTests(unittest.TestCase):
    def test_good_document_ok(self) -> None:
        report = check_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.headings), 4)

    def test_empty_document_reports_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), ["missing-unreleased"])
        self.assertEqual(report.findings[0].line, 0)

    def test_missing_unreleased(self) -> None:
        report = check_changelog("## [1.0.0]\n")
        self.assertEqual(codes(report), ["missing-unreleased"])

    def test_unreleased_not_first(self) -> None:
        report = check_changelog("## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(codes(report), ["unreleased-not-first"])
        self.assertEqual(report.findings[0].line, 2)

    def test_only_unreleased_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_malformed_version_reported(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0]\n")
        self.assertEqual(codes(report), ["malformed-version"])
        self.assertEqual(report.findings[0].line, 2)

    def test_duplicate_version(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["duplicate-version"])
        self.assertEqual(report.findings[0].line, 3)
        self.assertIn("line 2", report.findings[0].message)

    def test_duplicate_ignores_build_metadata(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n")
        self.assertEqual(codes(report), ["duplicate-version"])

    def test_duplicate_does_not_also_report_out_of_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [2.0.0]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["out-of-order", "duplicate-version"])

    def test_out_of_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertEqual(codes(report), ["out-of-order"])
        self.assertEqual(report.findings[0].line, 3)

    def test_prerelease_before_release_is_out_of_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["out-of-order"])
        self.assertEqual(report.findings[0].line, 3)

    def test_prerelease_after_release_is_ok(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertTrue(report.ok)

    def test_malformed_skipped_for_ordering(self) -> None:
        report = check_changelog("## [Unreleased]\n## [2.0.0]\n## [bogus]\n## [1.0.0]\n")
        self.assertEqual(codes(report), ["malformed-version"])

    def test_findings_sorted_deterministically(self) -> None:
        text = "## [1.0.0]\n## [1.0.0]\n## [2.0.0]\n"
        first = check_changelog(text).findings
        second = check_changelog(text).findings
        self.assertEqual(first, second)
        lines = [f.line for f in first]
        self.assertEqual(lines, sorted(lines))

    def test_findings_are_frozen_dataclasses(self) -> None:
        f = ChangelogFinding("out-of-order", 3, "x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            f.line = 1  # type: ignore[misc]

    def test_report_headings_are_heading_instances(self) -> None:
        report = check_changelog(GOOD)
        self.assertTrue(all(isinstance(h, Heading) for h in report.headings))

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(None)  # type: ignore[arg-type]

    def test_repeated_calls_have_no_side_effects(self) -> None:
        self.assertEqual(check_changelog(GOOD), check_changelog(GOOD))


if __name__ == "__main__":
    unittest.main()
