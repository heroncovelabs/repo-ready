import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_082 import (
    ChangelogGuardError,
    ChangelogHeading,
    Finding,
    GuardReport,
    SemVer,
    check_changelog,
    parse_changelog_headings,
)

HEADER = "# Changelog\n\n"
UNRELEASED = "## [Unreleased]\n\n"


def codes(text: str) -> list[str]:
    return [f.code for f in check_changelog(text).findings]


def doc(*sections: str) -> str:
    return HEADER + "".join(sections)


class TestSemVerParse(unittest.TestCase):
    def test_plain_version(self) -> None:
        v = SemVer.parse("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())
        self.assertEqual(str(v), "1.2.3")

    def test_prerelease_and_build(self) -> None:
        v = SemVer.parse("2.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "2.0.0-rc.1+build.5")

    def test_zero_components_allowed(self) -> None:
        self.assertEqual(SemVer.parse("0.0.0").core, "0.0.0")

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer.parse("01.2.3")

    def test_rejects_leading_zero_in_numeric_prerelease(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer.parse("1.0.0-01")

    def test_rejects_partial_version(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer.parse("1.2")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer.parse("v1.2.3")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer.parse("")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer.parse("1.2.3\n")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer.parse(123)  # type: ignore[arg-type]

    def test_constructor_rejects_negative_component(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer(-1, 0, 0)

    def test_constructor_rejects_bool_component(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_constructor_rejects_non_int_component(self) -> None:
        with self.assertRaises(ChangelogGuardError):
            SemVer("1", 0, 0)  # type: ignore[arg-type]


class TestSemVerPrecedence(unittest.TestCase):
    def ordered(self, *texts: str) -> list[str]:
        return [str(v) for v in sorted(texts, key=lambda t: SemVer.parse(t).precedence_key())]

    def test_numeric_components_compare_numerically(self) -> None:
        self.assertEqual(self.ordered("1.10.0", "1.9.0"), ["1.9.0", "1.10.0"])

    def test_major_minor_patch_order(self) -> None:
        self.assertEqual(
            self.ordered("1.0.1", "0.9.9", "1.1.0", "2.0.0"),
            ["0.9.9", "1.0.1", "1.1.0", "2.0.0"],
        )

    def test_prerelease_is_below_release(self) -> None:
        self.assertEqual(self.ordered("1.0.0", "1.0.0-rc.1"), ["1.0.0-rc.1", "1.0.0"])

    def test_semver_spec_prerelease_example(self) -> None:
        self.assertEqual(
            self.ordered(
                "1.0.0",
                "1.0.0-rc.1",
                "1.0.0-beta.11",
                "1.0.0-beta.2",
                "1.0.0-beta",
                "1.0.0-alpha.beta",
                "1.0.0-alpha.1",
                "1.0.0-alpha",
            ),
            [
                "1.0.0-alpha",
                "1.0.0-alpha.1",
                "1.0.0-alpha.beta",
                "1.0.0-beta",
                "1.0.0-beta.2",
                "1.0.0-beta.11",
                "1.0.0-rc.1",
                "1.0.0",
            ],
        )

    def test_numeric_prerelease_identifier_below_alphanumeric(self) -> None:
        self.assertEqual(self.ordered("1.0.0-alpha", "1.0.0-2"), ["1.0.0-2", "1.0.0-alpha"])

    def test_build_metadata_ignored_for_precedence(self) -> None:
        a = SemVer.parse("1.0.0+aaa")
        b = SemVer.parse("1.0.0+zzz")
        self.assertEqual(a.precedence_key(), b.precedence_key())


class TestParseHeadings(unittest.TestCase):
    def test_empty_input_yields_no_headings(self) -> None:
        self.assertEqual(parse_changelog_headings(""), ())

    def test_only_title_yields_no_headings(self) -> None:
        self.assertEqual(parse_changelog_headings("# Changelog\n"), ())

    def test_release_heading_with_date(self) -> None:
        (h,) = parse_changelog_headings("## [1.2.3] - 2024-01-02\n")
        self.assertEqual(h.line, 1)
        self.assertFalse(h.unreleased)
        self.assertEqual(h.version, SemVer(1, 2, 3))
        self.assertEqual(h.raw_version, "1.2.3")
        self.assertEqual(h.date, "2024-01-02")

    def test_release_heading_without_brackets_and_em_dash(self) -> None:
        (h,) = parse_changelog_headings("## 1.2.3 \u2014 2024-01-02\n")
        self.assertEqual(h.version, SemVer(1, 2, 3))
        self.assertEqual(h.date, "2024-01-02")

    def test_release_heading_without_date(self) -> None:
        (h,) = parse_changelog_headings("## [1.2.3]\n")
        self.assertIsNone(h.date)

    def test_unreleased_heading(self) -> None:
        (h,) = parse_changelog_headings("## [Unreleased]\n")
        self.assertTrue(h.unreleased)
        self.assertIsNone(h.version)
        self.assertIsNone(h.date)

    def test_unreleased_is_case_insensitive(self) -> None:
        (h,) = parse_changelog_headings("## [UNRELEASED]\n")
        self.assertTrue(h.unreleased)

    def test_non_release_level_two_heading_ignored(self) -> None:
        self.assertEqual(parse_changelog_headings("## About\n### Added\n"), ())

    def test_level_three_heading_ignored(self) -> None:
        self.assertEqual(parse_changelog_headings("### 1.2.3\n"), ())

    def test_fenced_code_headings_ignored(self) -> None:
        text = "```md\n## [9.9.9]\n```\n~~~\n## [8.8.8]\n~~~\n## [1.0.0]\n"
        self.assertEqual([h.raw_version for h in parse_changelog_headings(text)], ["1.0.0"])

    def test_unclosed_fence_hides_rest_of_document(self) -> None:
        self.assertEqual(parse_changelog_headings("```\n## [1.0.0]\n"), ())

    def test_fence_closes_only_with_matching_marker(self) -> None:
        text = "````\n```\n## [1.0.0]\n````\n## [2.0.0]\n"
        self.assertEqual([h.raw_version for h in parse_changelog_headings(text)], ["2.0.0"])

    def test_crlf_line_endings_and_line_numbers(self) -> None:
        text = "# Changelog\r\n\r\n## [Unreleased]\r\n\r\n## [1.0.0]\r\n"
        headings = parse_changelog_headings(text)
        self.assertEqual([h.line for h in headings], [3, 5])

    def test_invalid_version_kept_with_none_version(self) -> None:
        (h,) = parse_changelog_headings("## [1.2]\n")
        self.assertIsNone(h.version)
        self.assertEqual(h.raw_version, "1.2")

    def test_v_prefixed_version_is_candidate_but_invalid(self) -> None:
        (h,) = parse_changelog_headings("## [v1.2.3]\n")
        self.assertIsNone(h.version)
        self.assertEqual(h.raw_version, "v1.2.3")

    def test_bare_bracket_without_close_is_malformed_not_crash(self) -> None:
        (h,) = parse_changelog_headings("## [1.2.3\n")
        self.assertIsNone(h.version)

    def test_heading_is_frozen_dataclass(self) -> None:
        (h,) = parse_changelog_headings("## [Unreleased]\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            h.line = 5  # type: ignore[misc]

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_changelog_headings(None)  # type: ignore[arg-type]

    def test_parse_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            parse_changelog_headings(b"## [Unreleased]\n")  # type: ignore[arg-type]


class TestCheckChangelogHappyPath(unittest.TestCase):
    def test_well_formed_document_is_ok(self) -> None:
        text = doc(
            UNRELEASED,
            "## [2.0.0] - 2024-03-01\n\n- x\n\n",
            "## [1.10.0] - 2024-02-01\n\n## [1.9.0] - 2024-01-01\n",
            "## [1.0.0]\n\n## [1.0.0-rc.1]\n",
        )
        report = check_changelog(text)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.headings), 6)

    def test_empty_document_reports_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(report.headings, ())
        self.assertEqual([f.code for f in report.findings], ["missing-unreleased"])

    def test_unreleased_only_is_ok(self) -> None:
        self.assertTrue(check_changelog(doc(UNRELEASED)).ok)

    def test_report_is_deterministic(self) -> None:
        text = doc("## [1.0.0]\n", "## [2.0.0]\n", "## [1.0.0]\n")
        self.assertEqual(check_changelog(text), check_changelog(text))

    def test_report_and_finding_are_frozen(self) -> None:
        report = check_changelog("")
        self.assertIsInstance(report, GuardReport)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings = ()  # type: ignore[misc]
        self.assertIsInstance(report.findings[0], Finding)


class TestUnreleasedChecks(unittest.TestCase):
    def test_missing_unreleased(self) -> None:
        self.assertEqual(codes(doc("## [1.0.0]\n")), ["missing-unreleased"])

    def test_duplicate_unreleased_reported_with_line(self) -> None:
        report = check_changelog(doc(UNRELEASED, "## [Unreleased]\n"))
        self.assertEqual([f.code for f in report.findings], ["duplicate-unreleased"])
        self.assertEqual(report.findings[0].line, 5)

    def test_unreleased_after_release(self) -> None:
        text = doc("## [1.0.0] - 2024-01-01\n", UNRELEASED)
        self.assertEqual(codes(text), ["unreleased-not-first"])

    def test_unreleased_position_checked_against_first_release_only(self) -> None:
        text = doc(UNRELEASED, "## [1.0.0]\n", "## [0.9.0]\n")
        self.assertEqual(codes(text), [])


class TestVersionChecks(unittest.TestCase):
    def test_invalid_version_reported_with_line(self) -> None:
        report = check_changelog(doc(UNRELEASED, "## [1.2]\n"))
        self.assertEqual([f.code for f in report.findings], ["invalid-version"])
        self.assertEqual(report.findings[0].line, 5)

    def test_invalid_version_not_used_for_ordering(self) -> None:
        text = doc(UNRELEASED, "## [1.0.0]\n", "## [1.5]\n", "## [0.9.0]\n")
        self.assertEqual(codes(text), ["invalid-version"])

    def test_invalid_date_reported(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.0.0] - 2024-02-30\n")), ["invalid-date"])

    def test_malformed_date_reported(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.0.0] - 2024/01/01\n")), ["invalid-date"])

    def test_leap_day_valid(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.0.0] - 2024-02-29\n")), [])

    def test_missing_date_is_allowed(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.0.0]\n")), [])


class TestOrderingChecks(unittest.TestCase):
    def test_ascending_order_reported(self) -> None:
        report = check_changelog(doc(UNRELEASED, "## [1.0.0]\n", "## [1.1.0]\n"))
        self.assertEqual([f.code for f in report.findings], ["out-of-order"])
        self.assertEqual(report.findings[0].line, 6)

    def test_release_after_prerelease_is_out_of_order(self) -> None:
        self.assertEqual(
            codes(doc(UNRELEASED, "## [1.0.0-rc.1]\n", "## [1.0.0]\n")), ["out-of-order"]
        )

    def test_prerelease_after_release_is_in_order(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.0.0]\n", "## [1.0.0-rc.1]\n")), [])

    def test_numeric_not_lexical_ordering(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.10.0]\n", "## [1.9.0]\n")), [])
        self.assertEqual(codes(doc(UNRELEASED, "## [1.9.0]\n", "## [1.10.0]\n")), ["out-of-order"])

    def test_one_finding_per_out_of_order_pair(self) -> None:
        text = doc(UNRELEASED, "## [1.0.0]\n", "## [3.0.0]\n", "## [2.0.0]\n")
        report = check_changelog(text)
        self.assertEqual([f.line for f in report.findings], [6])

    def test_out_of_order_compares_against_previous_valid_release(self) -> None:
        text = doc(UNRELEASED, "## [2.0.0]\n", "## [junk]\n", "## [2.5.0]\n")
        self.assertEqual(codes(text), ["out-of-order"])


class TestDuplicateChecks(unittest.TestCase):
    def test_duplicate_version_reported(self) -> None:
        report = check_changelog(doc(UNRELEASED, "## [1.0.0]\n", "## [1.0.0]\n"))
        self.assertEqual([f.code for f in report.findings], ["duplicate-version"])
        self.assertEqual(report.findings[0].line, 6)
        self.assertIn("line 5", report.findings[0].message)

    def test_duplicate_ignores_build_metadata(self) -> None:
        text = doc(UNRELEASED, "## [1.0.0+a]\n", "## [1.0.0+b]\n")
        self.assertEqual(codes(text), ["duplicate-version"])

    def test_duplicate_is_not_also_out_of_order(self) -> None:
        text = doc(UNRELEASED, "## [1.0.0]\n", "## [1.0.0]\n")
        self.assertNotIn("out-of-order", codes(text))

    def test_same_core_different_prerelease_not_duplicate(self) -> None:
        self.assertEqual(codes(doc(UNRELEASED, "## [1.0.0]\n", "## [1.0.0-rc.1]\n")), [])


class TestFindingOrdering(unittest.TestCase):
    def test_findings_sorted_by_line_then_code(self) -> None:
        text = doc("## [1.0.0]\n", "## [1.0.0]\n", "## [1.2]\n", "## [Unreleased]\n")
        report = check_changelog(text)
        keys = [(f.line if f.line is not None else 0, f.code) for f in report.findings]
        self.assertEqual(keys, sorted(keys))

    def test_missing_unreleased_finding_has_no_line_and_sorts_first(self) -> None:
        report = check_changelog("## [1.2]\n")
        self.assertIsNone(report.findings[0].line)
        self.assertEqual(report.findings[0].code, "missing-unreleased")


class TestInputValidation(unittest.TestCase):
    def test_check_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(None)  # type: ignore[arg-type]

    def test_check_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(["## [Unreleased]"])  # type: ignore[arg-type]

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(ChangelogGuardError, ValueError))

    def test_heading_dataclass_fields(self) -> None:
        names = [f.name for f in dataclasses.fields(ChangelogHeading)]
        self.assertEqual(
            names, ["line", "title", "raw_version", "unreleased", "version", "date"]
        )


if __name__ == "__main__":
    unittest.main()
