import json
import unittest

from repo_ready.changelog_lint import lint_changelog

VALID = """# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added

- Upcoming feature.

## [1.2.0] - 2026-01-02

### Added

- Shiny new feature.

## [1.1.0] - 2025-12-01

### Fixed

- A nasty bug.

## [1.0.0] - 2025-01-01

- Initial release.
"""


class TestHappyPath(unittest.TestCase):
    def test_full_changelog_is_ok(self) -> None:
        result = lint_changelog(VALID)
        self.assertTrue(result["ok"])
        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["problems"], [])
        self.assertEqual(result["warnings"], [])
        self.assertTrue(result["unreleased"])
        self.assertTrue(result["has_unreleased"])
        self.assertEqual(result["versions"], ["1.2.0", "1.1.0", "1.0.0"])
        self.assertEqual(
            result["sections"],
            [
                {"version": "1.2.0", "date": "2026-01-02", "line": 11},
                {"version": "1.1.0", "date": "2025-12-01", "line": 17},
                {"version": "1.0.0", "date": "2025-01-01", "line": 23},
            ],
        )
        self.assertEqual(result["findings"], [])

    def test_unreleased_only_is_ok(self) -> None:
        result = lint_changelog("# Changelog\n\n## [Unreleased]\n")
        self.assertTrue(result["ok"])
        self.assertEqual(result["versions"], [])
        self.assertEqual(result["sections"], [])

    def test_bare_versions_v_prefix_and_no_brackets(self) -> None:
        text = (
            "## Unreleased\n"
            "## v2.0.0 - 2026-02-03\n"
            "- a\n"
            "## 1.9.0 - 2026-01-01\n"
            "- b\n"
        )
        result = lint_changelog(text)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["versions"], ["2.0.0", "1.9.0"])

    def test_prerelease_build_and_yanked_headings(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [2.0.0-rc.1+build.5] - 2026-03-01 [YANKED]\n"
            "- rc\n"
            "## [1.0.0+build.1] - 2026-02-01\n"
            "- release\n"
        )
        result = lint_changelog(text)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(
            result["versions"], ["2.0.0-rc.1+build.5", "1.0.0+build.1"]
        )

    def test_non_version_headings_and_code_fences_are_ignored(self) -> None:
        text = (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "## About\n"
            "\n"
            "```markdown\n"
            "## [9.9.9] - 2020-01-01\n"
            "- \n"
            "## [Unreleased]\n"
            "```\n"
            "\n"
            "## [1.0.0] - 2024-02-29\n"
            "\n"
            "---\n"
            "\n"
            "- leap day\n"
        )
        result = lint_changelog(text)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["versions"], ["1.0.0"])

    def test_thematic_breaks_are_not_empty_bullets(self) -> None:
        for marker in ("---", "- - -", "***", "* * *", "___"):
            with self.subTest(marker=marker):
                text = f"## [Unreleased]\n\n{marker}\n"
                self.assertTrue(lint_changelog(text)["ok"])


class TestUnreleased(unittest.TestCase):
    def test_missing_unreleased(self) -> None:
        result = lint_changelog("# Changelog\n\n## [1.0.0] - 2024-01-01\n\n- x\n")
        self.assertFalse(result["ok"])
        self.assertFalse(result["unreleased"])
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("Unreleased", result["errors"][0])
        self.assertEqual(result["findings"][0]["rule"], "missing-unreleased")

    def test_unreleased_is_case_insensitive(self) -> None:
        self.assertTrue(lint_changelog("## [unreleased]\n")["ok"])
        self.assertTrue(lint_changelog("## UNRELEASED\n")["ok"])

    def test_duplicate_unreleased(self) -> None:
        result = lint_changelog("## [Unreleased]\n\n## [Unreleased]\n")
        self.assertFalse(result["ok"])
        self.assertIn("duplicate Unreleased", result["errors"][0])

    def test_unreleased_must_precede_versions(self) -> None:
        text = "## [1.0.0] - 2024-01-01\n\n- x\n\n## [Unreleased]\n"
        result = lint_changelog(text)
        self.assertFalse(result["ok"])
        self.assertIn("must come before", result["errors"][0])


class TestVersionHeadings(unittest.TestCase):
    def test_missing_date(self) -> None:
        result = lint_changelog("## [Unreleased]\n\n## [1.0.0]\n\n- x\n")
        self.assertFalse(result["ok"])
        self.assertIn("no ISO date", result["errors"][0])
        self.assertIn("date", result["errors"][0])

    def test_bad_date_formats(self) -> None:
        for date in ("2024-1-01", "2024-01-1", "01/01/2024", "20240101", "yesterday"):
            with self.subTest(date=date):
                text = f"## [Unreleased]\n\n## [1.0.0] - {date}\n\n- x\n"
                result = lint_changelog(text)
                self.assertFalse(result["ok"])
                self.assertIn("date", result["errors"][0])

    def test_impossible_calendar_dates(self) -> None:
        for date in ("2023-02-29", "2024-13-01", "2024-00-10", "2024-01-32"):
            with self.subTest(date=date):
                text = f"## [Unreleased]\n\n## [1.0.0] - {date}\n\n- x\n"
                result = lint_changelog(text)
                self.assertFalse(result["ok"])
                self.assertIn("invalid date", result["errors"][0])

    def test_leap_day_is_valid(self) -> None:
        text = "## [Unreleased]\n\n## [1.0.0] - 2024-02-29\n\n- x\n"
        self.assertTrue(lint_changelog(text)["ok"])

    def test_bad_semantic_versions(self) -> None:
        for version in ("1.0", "1", "1.0.0.0", "01.0.0", "1.0.0-", "1.0.0-01"):
            with self.subTest(version=version):
                text = f"## [Unreleased]\n\n## [{version}] - 2024-01-01\n\n- x\n"
                result = lint_changelog(text)
                self.assertFalse(result["ok"])
                self.assertIn("semantic version", result["errors"][0])

    def test_separator_variants(self) -> None:
        for separator in (" - ", " – ", " — ", "-", " – "):
            with self.subTest(separator=separator):
                text = f"## [Unreleased]\n\n## [1.0.0]{separator}2024-01-01\n\n- x\n"
                self.assertTrue(lint_changelog(text)["ok"])


class TestOrdering(unittest.TestCase):
    def test_ascending_versions_are_rejected(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0.0] - 2024-01-01\n- old\n"
            "## [1.1.0] - 2024-02-01\n- new\n"
        )
        result = lint_changelog(text)
        self.assertFalse(result["ok"])
        self.assertIn("out of order", result["errors"][0])
        self.assertIn("1.1.0", result["errors"][0])

    def test_prerelease_precedence(self) -> None:
        good = (
            "## [Unreleased]\n"
            "## [2.0.0] - 2024-03-01\n- final\n"
            "## [2.0.0-rc.2] - 2024-02-01\n- rc2\n"
            "## [2.0.0-rc.1] - 2024-01-01\n- rc1\n"
        )
        self.assertTrue(lint_changelog(good)["ok"])

        bad = (
            "## [Unreleased]\n"
            "## [2.0.0-rc.1] - 2024-01-01\n- rc1\n"
            "## [2.0.0-rc.2] - 2024-02-01\n- rc2\n"
        )
        result = lint_changelog(bad)
        self.assertFalse(result["ok"])
        self.assertIn("out of order", result["errors"][0])

    def test_release_outranks_its_prerelease(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0.0] - 2024-02-01\n- final\n"
            "## [1.0.0-rc.1] - 2024-01-01\n- rc\n"
        )
        self.assertTrue(lint_changelog(text)["ok"])

    def test_build_metadata_does_not_break_order(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0.0+build.2] - 2024-02-01\n- a\n"
            "## [1.0.0+build.1] - 2024-01-01\n- b\n"
        )
        self.assertTrue(lint_changelog(text)["ok"])


class TestDuplicates(unittest.TestCase):
    def test_exact_duplicate(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0.0] - 2024-01-01\n- a\n"
            "## [1.0.0] - 2024-02-01\n- b\n"
        )
        result = lint_changelog(text)
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("duplicate version", result["errors"][0])

    def test_v_prefix_and_brackets_still_duplicate(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0.0] - 2024-01-01\n- a\n"
            "## v1.0.0 - 2024-02-01\n- b\n"
        )
        result = lint_changelog(text)
        self.assertFalse(result["ok"])
        self.assertIn("duplicate version", result["errors"][0])

    def test_build_metadata_versions_are_distinct(self) -> None:
        text = (
            "## [Unreleased]\n"
            "## [1.0.0+build.2] - 2024-02-01\n- a\n"
            "## [1.0.0+build.1] - 2024-01-01\n- b\n"
        )
        self.assertTrue(lint_changelog(text)["ok"])


class TestBulletEntries(unittest.TestCase):
    def test_empty_bullets_are_rejected(self) -> None:
        for bullet in ("-", "-   ", "*", "* ", "+", "+\t"):
            with self.subTest(bullet=bullet):
                text = f"## [Unreleased]\n\n{bullet}\n"
                result = lint_changelog(text)
                self.assertFalse(result["ok"])
                self.assertIn("empty bullet", result["errors"][0])

    def test_bullets_with_content_are_ok(self) -> None:
        text = (
            "## [Unreleased]\n"
            "- added\n"
            "* changed\n"
            "+ fixed\n"
            "  - nested\n"
        )
        self.assertTrue(lint_changelog(text)["ok"])

    def test_empty_bullets_inside_fences_are_ignored(self) -> None:
        text = "## [Unreleased]\n\n~~~\n-\n*  \n~~~\n"
        self.assertTrue(lint_changelog(text)["ok"])


class TestResultShape(unittest.TestCase):
    def test_result_is_json_serializable(self) -> None:
        result = lint_changelog(VALID)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_result_is_deterministic(self) -> None:
        self.assertEqual(lint_changelog(VALID), lint_changelog(VALID))

    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (None, b"## [Unreleased]\n", 42, []):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lint_changelog(bad)  # type: ignore[arg-type]

    def test_error_findings_carry_line_rule_and_message(self) -> None:
        text = "## [Unreleased]\n\n## [1.0.0]\n\n-\n"
        result = lint_changelog(text)
        self.assertFalse(result["ok"])
        for finding in result["findings"]:
            self.assertIsInstance(finding["line"], int)
            self.assertIsInstance(finding["rule"], str)
            self.assertIsInstance(finding["message"], str)
        self.assertEqual(
            [finding["rule"] for finding in result["findings"]],
            ["missing-date", "empty-bullet"],
        )


if __name__ == "__main__":
    unittest.main()