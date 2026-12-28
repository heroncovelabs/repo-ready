import unittest

from repo_ready.d28a_changelog_guard_152 import (
    ChangelogError,
    Section,
    parse_changelog,
    parse_version,
    validate_changelog,
)

GOOD = """# Changelog

## [Unreleased]
- x

## [1.2.0] - 2024-02-01
## [1.1.0] - 2024-01-01 [YANKED]
## [1.0.0] - 2023-12-31
"""


def codes(text: str) -> list[str]:
    return [i.code for i in validate_changelog(text).issues]


class TestParse(unittest.TestCase):
    def test_happy(self) -> None:
        sections = parse_changelog(GOOD)
        self.assertEqual(sections[0], Section(3, None, None))
        self.assertEqual([s.version for s in sections[1:]], [(1, 2, 0), (1, 1, 0), (1, 0, 0)])
        self.assertEqual(sections[1].date, "2024-02-01")

    def test_empty(self) -> None:
        self.assertEqual(parse_changelog(""), ())

    def test_ignores_fences_and_other_levels(self) -> None:
        text = "### Added\n```\n## garbage\n```\n## [Unreleased]\n"
        self.assertEqual(len(parse_changelog(text)), 1)

    def test_malformed_headings(self) -> None:
        bad = [
            "## 1.0.0",
            "## [1.0] - 2024-01-01",
            "## [v1.0.0] - 2024-01-01",
            "## [01.0.0] - 2024-01-01",
            "## [1.0.0] - 2024-13-01",
            "## [1.0.0] - 2024-01-01 extra",
            "## [unreleased]",
            "## [1.0.0]",
            "## ",
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(ChangelogError):
                parse_changelog(line + "\n")

    def test_non_string(self) -> None:
        for value in (None, 3, b"x", ["a"]):
            with self.subTest(value=value), self.assertRaises(ChangelogError):
                parse_changelog(value)  # type: ignore[arg-type]

    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), (0, 0, 0))
        for bad in ("1.0", "1.0.0.0", "a.b.c", "1.0.0-rc1", " 1.0.0", "", None):
            with self.subTest(bad=bad), self.assertRaises(ChangelogError):
                parse_version(bad)  # type: ignore[arg-type]


class TestValidate(unittest.TestCase):
    def test_ok(self) -> None:
        report = validate_changelog(GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())

    def test_empty_missing_unreleased(self) -> None:
        self.assertEqual(codes(""), ["missing_unreleased"])

    def test_unreleased_not_first(self) -> None:
        text = "## [1.0.0] - 2024-01-01\n## [Unreleased]\n"
        self.assertEqual(codes(text), ["unreleased_not_first"])

    def test_duplicates(self) -> None:
        text = "## [Unreleased]\n## [Unreleased]\n## [1.0.0] - 2024-01-01\n## [1.0.0] - 2023-01-01\n"
        report = validate_changelog(text)
        self.assertEqual([(i.code, i.line) for i in report.issues], [("duplicate_version", 2), ("duplicate_version", 4)])

    def test_order(self) -> None:
        text = "## [Unreleased]\n## [1.0.0] - 2024-01-01\n## [1.0.1] - 2024-02-01\n"
        report = validate_changelog(text)
        self.assertEqual([(i.code, i.line) for i in report.issues], [("order_violation", 3)])
        self.assertIn("1.0.1", report.issues[0].message)

    def test_numeric_not_lexical_order(self) -> None:
        text = "## [Unreleased]\n## [1.10.0] - 2024-02-01\n## [1.9.0] - 2024-01-01\n"
        self.assertTrue(validate_changelog(text).ok)

    def test_deterministic(self) -> None:
        text = "## [1.0.0] - 2024-01-01\n## [1.1.0] - 2024-01-02\n"
        self.assertEqual(validate_changelog(text), validate_changelog(text))
        self.assertEqual(codes(text), ["missing_unreleased", "order_violation"])

    def test_malformed_raises(self) -> None:
        with self.assertRaises(ChangelogError):
            validate_changelog("## nonsense\n")


if __name__ == "__main__":
    unittest.main()
