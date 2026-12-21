import dataclasses
import unittest

from repo_ready.changelog_check import ChangelogIssue, validate_changelog


def release(heading: str, body: str = "- change") -> str:
    return f"## {heading}\n\n{body}\n\n"


def codes(text: str) -> list[str]:
    return [issue.code for issue in validate_changelog(text)]


class TestValidDocuments(unittest.TestCase):
    def test_keep_a_changelog_document(self) -> None:
        text = (
            "\ufeff# Changelog\n\nIntro.\n\n## [Unreleased]\n\n"
            "## [2.0.0](https://example.invalid/2) - 2024-03-01\n\n### Added\n\n- a\n\n"
            "## v1.1.0 (2024-02-01)\n\n- b\n\n"
            "## [1.0.0] \u2014 2024-01-01 [YANKED] ##\n\n- c\n\n"
            "[2.0.0]: https://example.invalid/2\n"
        )
        self.assertEqual(validate_changelog(text), ())
        self.assertEqual(validate_changelog(text.replace("\n", "\r\n")), ())

    def test_document_without_releases(self) -> None:
        self.assertEqual(validate_changelog(""), ())
        self.assertEqual(validate_changelog("# Changelog\n"), ())

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            validate_changelog(b"## 1.0.0")  # type: ignore[arg-type]


class TestHeadingsAndDates(unittest.TestCase):
    def test_invalid_versions(self) -> None:
        for heading in ("1.0", "01.0.0", "1.0.0-01", "1.0.0.0", "Notes", "[1.0.0", ""):
            with self.subTest(heading=heading):
                self.assertEqual(
                    codes(release(f"{heading} - 2024-01-01")), ["invalid-heading"]
                )

    def test_missing_date(self) -> None:
        self.assertEqual(codes(release("1.0.0")), ["missing-date"])

    def test_invalid_dates(self) -> None:
        for suffix in (
            "- 2023-02-29",
            "- 2024-13-01",
            "- 2024-1-01",
            "- 20240101",
            "- January 1, 2024",
            "2024-01-01",
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(codes(release(f"1.0.0 {suffix}")), ["invalid-date"])

    def test_unreleased_suffix(self) -> None:
        self.assertEqual(
            codes(release("Unreleased - 2024-01-01")), ["invalid-heading"]
        )


class TestOrderAndDuplicates(unittest.TestCase):
    def document(self, *versions: str) -> str:
        return "".join(release(f"{version} - 2024-01-01") for version in versions)

    def test_semver_precedence(self) -> None:
        ordered = (
            "10.0.0",
            "2.0.0",
            "1.0.0",
            "1.0.0-rc.1",
            "1.0.0-beta.11",
            "1.0.0-beta.2",
            "1.0.0-beta",
            "1.0.0-alpha.beta",
            "1.0.0-alpha.1",
            "1.0.0-alpha",
        )
        self.assertEqual(validate_changelog(self.document(*ordered)), ())
        for newer, older in zip(ordered, ordered[1:]):
            with self.subTest(newer=newer, older=older):
                self.assertEqual(
                    codes(self.document(older, newer)), ["version-order"]
                )

    def test_build_metadata_does_not_affect_order(self) -> None:
        self.assertEqual(codes(self.document("1.0.0+a", "1.0.0+b")), [])

    def test_huge_version_numbers(self) -> None:
        huge = "9" * 5000 + ".0.0"
        self.assertEqual(codes(self.document(huge, "1.0.0")), [])

    def test_unreleased_must_be_first(self) -> None:
        text = self.document("1.0.0") + release("Unreleased")
        self.assertEqual(codes(text), ["version-order"])

    def test_duplicates(self) -> None:
        issues = validate_changelog(self.document("2.0.0", "1.0.0", "v2.0.0"))
        self.assertEqual(
            issues,
            (
                ChangelogIssue(
                    9, "duplicate-version", "version 2.0.0 already appears on line 1"
                ),
            ),
        )
        self.assertEqual(
            codes(release("Unreleased") + release("[unreleased]")),
            ["duplicate-version"],
        )


class TestSections(unittest.TestCase):
    def test_empty_sections(self) -> None:
        for body in (
            "",
            "### Added",
            "-",
            "- [ ]",
            "---",
            "<!-- todo -->",
            "<!--\n- hidden\n-->",
            "```\n```",
            "[1.0.0]: https://example.invalid/1",
        ):
            with self.subTest(body=body):
                self.assertEqual(
                    codes(release("1.0.0 - 2024-01-01", body)), ["empty-section"]
                )

    def test_level_one_heading_ends_section(self) -> None:
        text = "## 1.0.0 - 2024-01-01\n# Appendix\ntext\n"
        self.assertEqual(codes(text), ["empty-section"])

    def test_headings_in_code_and_comments_are_ignored(self) -> None:
        for body in ("```md\n## nope\n```", "~~~~\n~~~\n## nope\n~~~~", "<!--\n## no\n--> x"):
            with self.subTest(body=body):
                self.assertEqual(codes(release("1.0.0 - 2024-01-01", body)), [])


class TestDeterminism(unittest.TestCase):
    def test_issues_are_sorted_and_immutable(self) -> None:
        text = release("1.0.0", "") + release("2.0.0 - nope")
        issues = validate_changelog(text)
        self.assertEqual(issues, validate_changelog(text))
        self.assertEqual(
            [(issue.line, issue.code) for issue in issues],
            [
                (1, "empty-section"),
                (1, "missing-date"),
                (5, "invalid-date"),
                (5, "version-order"),
            ],
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            issues[0].line = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
