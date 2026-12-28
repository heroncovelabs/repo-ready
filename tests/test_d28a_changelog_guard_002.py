import dataclasses
import unittest

from repo_ready.d28a_changelog_guard_002 import (
    ChangelogIssue,
    ChangelogReport,
    ReleaseHeading,
    SemVer,
    check_changelog,
    parse_headings,
    parse_semver,
)

GOOD = """# Changelog

## [Unreleased]

### Added
- thing

## [1.2.0] - 2024-02-01
- x

## [1.1.0] - 2024-01-01
- y

## [1.0.0] - 2023-12-01
- z
"""


def rules(report: ChangelogReport) -> list[str]:
    return [issue.rule for issue in report.issues]


class TestParseSemver(unittest.TestCase):
    def test_plain_version(self) -> None:
        v = parse_semver("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch, v.prerelease, v.build), (1, 2, 3, (), ""))

    def test_prerelease_and_build(self) -> None:
        v = parse_semver("2.0.0-rc.1.alpha+build.5")
        self.assertEqual(v.prerelease, ("rc", 1, "alpha"))
        self.assertEqual(v.build, "build.5")
        self.assertEqual(str(v), "2.0.0-rc.1.alpha+build.5")

    def test_zero_version_is_valid(self) -> None:
        self.assertEqual(parse_semver("0.0.0").core(), "0.0.0")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver(1)  # type: ignore[arg-type]

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("")

    def test_rejects_leading_v(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("v1.2.3")

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("01.2.3")

    def test_rejects_missing_patch(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.2")

    def test_rejects_whitespace(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver(" 1.2.3")

    def test_rejects_leading_zero_prerelease_number(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-01")


class TestPrecedence(unittest.TestCase):
    def key(self, text: str) -> tuple:
        return parse_semver(text).precedence_key()

    def test_numeric_components_compare_numerically(self) -> None:
        self.assertLess(self.key("1.9.0"), self.key("1.10.0"))
        self.assertLess(self.key("1.0.9"), self.key("1.0.10"))

    def test_prerelease_is_lower_than_release(self) -> None:
        self.assertLess(self.key("1.0.0-rc.1"), self.key("1.0.0"))

    def test_numeric_prerelease_ids_lower_than_alphanumeric(self) -> None:
        self.assertLess(self.key("1.0.0-1"), self.key("1.0.0-alpha"))

    def test_prerelease_ids_compare_numerically(self) -> None:
        self.assertLess(self.key("1.0.0-alpha.2"), self.key("1.0.0-alpha.10"))

    def test_longer_prerelease_wins_when_prefix_equal(self) -> None:
        self.assertLess(self.key("1.0.0-alpha"), self.key("1.0.0-alpha.1"))

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(self.key("1.0.0+a"), self.key("1.0.0+b"))

    def test_semver_is_frozen(self) -> None:
        v = parse_semver("1.0.0")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            v.major = 2  # type: ignore[misc]


class TestParseHeadings(unittest.TestCase):
    def test_happy_path_document_order(self) -> None:
        headings = parse_headings(GOOD)
        self.assertEqual(
            [(h.line, h.unreleased, h.version and h.version.core()) for h in headings],
            [(3, True, None), (8, False, "1.2.0"), (11, False, "1.1.0"), (14, False, "1.0.0")],
        )

    def test_date_is_captured(self) -> None:
        headings = parse_headings("## [1.0.0] - 2024-01-31\n")
        self.assertEqual(headings[0].date, "2024-01-31")

    def test_unbracketed_version_heading(self) -> None:
        headings = parse_headings("## 1.0.0\n")
        self.assertEqual(headings[0].version, SemVer(1, 0, 0))

    def test_unreleased_is_case_insensitive(self) -> None:
        headings = parse_headings("## [unreleased]\n")
        self.assertTrue(headings[0].unreleased)
        self.assertIsNone(headings[0].version)

    def test_non_release_headings_ignored(self) -> None:
        headings = parse_headings("# Changelog\n## About\n### 1.0.0\n### Added\n")
        self.assertEqual(headings, ())

    def test_fenced_code_block_ignored(self) -> None:
        text = "```md\n## [9.9.9]\n```\n## [1.0.0]\n"
        self.assertEqual([h.line for h in parse_headings(text)], [4])

    def test_tilde_fence_ignored(self) -> None:
        text = "~~~\n## [9.9.9]\n~~~\n## [1.0.0]\n"
        self.assertEqual([h.line for h in parse_headings(text)], [4])

    def test_unclosed_fence_hides_rest(self) -> None:
        self.assertEqual(parse_headings("```\n## [1.0.0]\n"), ())

    def test_crlf_line_endings(self) -> None:
        headings = parse_headings("## [Unreleased]\r\n## [1.0.0]\r\n")
        self.assertEqual([h.line for h in headings], [1, 2])

    def test_bom_is_stripped(self) -> None:
        headings = parse_headings("\ufeff## [Unreleased]\n")
        self.assertEqual(len(headings), 1)

    def test_empty_input(self) -> None:
        self.assertEqual(parse_headings(""), ())

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_headings(None)  # type: ignore[arg-type]

    def test_heading_is_frozen_dataclass(self) -> None:
        h = parse_headings("## [Unreleased]\n")[0]
        self.assertIsInstance(h, ReleaseHeading)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            h.line = 5  # type: ignore[misc]


class TestCheckChangelogHappyPath(unittest.TestCase):
    def test_good_changelog_is_ok(self) -> None:
        report = check_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertTrue(report.has_unreleased)
        self.assertEqual(report.issues, ())

    def test_only_unreleased_is_ok(self) -> None:
        self.assertTrue(check_changelog("## [Unreleased]\n").ok)

    def test_prerelease_ordering_is_accepted(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n## [2.0.0-rc.1]\n## [1.0.0]\n"
        self.assertTrue(check_changelog(text).ok)

    def test_report_is_deterministic(self) -> None:
        self.assertEqual(check_changelog(GOOD), check_changelog(GOOD))

    def test_issue_and_report_are_frozen(self) -> None:
        issue = ChangelogIssue("r", 1, "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            issue.line = 2  # type: ignore[misc]


class TestUnreleasedRule(unittest.TestCase):
    def test_missing_unreleased_reported(self) -> None:
        report = check_changelog("## [1.0.0]\n")
        self.assertFalse(report.has_unreleased)
        self.assertEqual(rules(report), ["unreleased-missing"])
        self.assertEqual(report.issues[0].line, 0)

    def test_empty_document_reports_missing_unreleased(self) -> None:
        report = check_changelog("")
        self.assertFalse(report.ok)
        self.assertEqual(rules(report), ["unreleased-missing"])
        self.assertEqual(report.headings, ())

    def test_duplicate_unreleased_reported_at_second_occurrence(self) -> None:
        report = check_changelog("## [Unreleased]\n## [Unreleased]\n")
        self.assertEqual(rules(report), ["unreleased-duplicate"])
        self.assertEqual(report.issues[0].line, 2)

    def test_unreleased_after_release_reported(self) -> None:
        report = check_changelog("## [1.0.0]\n## [Unreleased]\n")
        self.assertEqual(rules(report), ["unreleased-position"])
        self.assertEqual(report.issues[0].line, 2)

    def test_unreleased_position_not_checked_when_it_is_first(self) -> None:
        self.assertNotIn("unreleased-position", rules(check_changelog("## [Unreleased]\n## [1.0.0]\n")))


class TestVersionRules(unittest.TestCase):
    def test_invalid_version_reported_not_fatal(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.2]\n## [0.1.0]\n")
        self.assertEqual(rules(report), ["invalid-version"])
        self.assertEqual(report.issues[0].line, 2)
        self.assertEqual([str(h.version) for h in report.headings if h.version], ["0.1.0"])

    def test_leading_v_is_invalid_version(self) -> None:
        report = check_changelog("## [Unreleased]\n## [v1.0.0]\n")
        self.assertEqual(rules(report), ["invalid-version"])

    def test_duplicate_version_reported_at_later_line(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertEqual(rules(report), ["duplicate-version"])
        self.assertEqual(report.issues[0].line, 3)
        self.assertIn("line 2", report.issues[0].message)

    def test_duplicate_ignoring_build_metadata(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0+a]\n## [1.0.0+b]\n")
        self.assertEqual(rules(report), ["duplicate-version"])

    def test_same_core_different_prerelease_not_duplicate(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertNotIn("duplicate-version", rules(report))

    def test_duplicate_does_not_also_report_order(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n")
        self.assertNotIn("semver-order", rules(report))

    def test_ascending_order_reported(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.1.0]\n")
        self.assertEqual(rules(report), ["semver-order"])
        self.assertEqual(report.issues[0].line, 3)

    def test_ordering_numeric_not_lexical(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.10.0]\n## [1.9.0]\n")
        self.assertTrue(report.ok)

    def test_prerelease_after_release_is_order_violation(self) -> None:
        report = check_changelog("## [Unreleased]\n## [1.0.0]\n## [1.0.0-rc.1]\n")
        self.assertTrue(report.ok)
        report2 = check_changelog("## [Unreleased]\n## [1.0.0-rc.1]\n## [1.0.0]\n")
        self.assertEqual(rules(report2), ["semver-order"])

    def test_order_checked_across_unreleased_free_gaps(self) -> None:
        text = "## [Unreleased]\n## [2.0.0]\n### Added\n## [1.0.0]\n## [3.0.0]\n"
        report = check_changelog(text)
        self.assertEqual(rules(report), ["semver-order"])
        self.assertEqual(report.issues[0].line, 5)


class TestDeterministicOrdering(unittest.TestCase):
    def test_issues_sorted_by_line(self) -> None:
        text = "## [1.0.0]\n## [0.1]\n## [1.0.0]\n"
        report = check_changelog(text)
        lines = [issue.line for issue in report.issues]
        self.assertEqual(lines, sorted(lines))

    def test_issues_sorted_by_rule_on_same_line(self) -> None:
        # Line 2 is both an invalid heading placement and a duplicate Unreleased.
        text = "## [Unreleased]\n## [Unreleased]\n## [1.0.0]\n## [1.0.0]\n"
        report = check_changelog(text)
        self.assertEqual([(i.line, i.rule) for i in report.issues], [(2, "unreleased-duplicate"), (4, "duplicate-version")])

    def test_missing_unreleased_sorted_first(self) -> None:
        report = check_changelog("## [1.0.0]\n## [0.1.0]\n## [0.1.0]\n")
        self.assertEqual(report.issues[0].rule, "unreleased-missing")
        self.assertEqual(report.issues[0].line, 0)


class TestInputValidation(unittest.TestCase):
    def test_check_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(b"## [Unreleased]\n")  # type: ignore[arg-type]

    def test_check_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(None)  # type: ignore[arg-type]

    def test_check_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            check_changelog(["## [Unreleased]"])  # type: ignore[arg-type]

    def test_type_error_message_names_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "int"):
            check_changelog(3)  # type: ignore[arg-type]

    def test_parse_semver_error_message_contains_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "'x.y.z'"):
            parse_semver("x.y.z")


if __name__ == "__main__":
    unittest.main()
