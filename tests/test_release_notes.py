import dataclasses
import unittest

from repo_ready.release_notes import (
    CommitEntry,
    parse_conventional_commits,
    render_changelog_section,
    suggest_next_version,
)

SUBJECTS = [
    "feat(cli): add --json flag",
    "fix: handle empty lockfile",
    "chore: bump tooling",
    "refactor(api)!: drop legacy endpoint",
    "perf(scan): cache directory walk",
    "docs: update README",
    "feat: support workspaces",
]


class TestParseConventionalCommits(unittest.TestCase):
    def test_parses_type_scope_breaking_and_description(self) -> None:
        self.assertEqual(
            parse_conventional_commits(SUBJECTS),
            [
                CommitEntry("feat", "add --json flag", "cli"),
                CommitEntry("fix", "handle empty lockfile"),
                CommitEntry("chore", "bump tooling"),
                CommitEntry("refactor", "drop legacy endpoint", "api", breaking=True),
                CommitEntry("perf", "cache directory walk", "scan"),
                CommitEntry("docs", "update README"),
                CommitEntry("feat", "support workspaces"),
            ],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_conventional_commits([]), [])

    def test_malformed_lines_are_skipped(self) -> None:
        lines = [
            "",
            "   ",
            "Merge pull request #20 from org/branch",
            "feat add thing",
            "feat:",
            "feat:   ",
            "feat:no space",
            "(scope): missing type",
            "feat(a(b)): nested scope",
            None,
            42,
            "fix: kept",
        ]
        self.assertEqual(parse_conventional_commits(lines), [CommitEntry("fix", "kept")])

    def test_normalizes_case_whitespace_and_blank_scope(self) -> None:
        entries = parse_conventional_commits(["  FEAT( ui ): shiny  ", "fix(): blank scope"])
        self.assertEqual(
            entries,
            [CommitEntry("feat", "shiny", "ui"), CommitEntry("fix", "blank scope")],
        )

    def test_only_first_line_of_multiline_message_is_used(self) -> None:
        entries = parse_conventional_commits(["fix!: subject\r\n\r\nBody text here"])
        self.assertEqual(entries, [CommitEntry("fix", "subject", breaking=True)])

    def test_entry_is_frozen(self) -> None:
        entry = CommitEntry("feat", "x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.type = "fix"  # type: ignore[misc]

    def test_groups(self) -> None:
        self.assertEqual(CommitEntry("feat", "x").group, "Features")
        self.assertEqual(CommitEntry("fix", "x").group, "Fixes")
        self.assertEqual(CommitEntry("perf", "x").group, "Fixes")
        self.assertEqual(CommitEntry("ci", "x").group, "Chores")
        self.assertEqual(CommitEntry("feat", "x", breaking=True).group, "Breaking Changes")


class TestSuggestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        entries = parse_conventional_commits(SUBJECTS)
        self.assertEqual(suggest_next_version("1.4.2", entries), "2.0.0")

    def test_feature_bumps_minor(self) -> None:
        entries = parse_conventional_commits(["fix: a", "feat: b"])
        self.assertEqual(suggest_next_version("1.4.2", entries), "1.5.0")

    def test_fix_or_chore_bumps_patch(self) -> None:
        self.assertEqual(suggest_next_version("1.4.2", [CommitEntry("fix", "a")]), "1.4.3")
        self.assertEqual(suggest_next_version("1.4.2", [CommitEntry("chore", "a")]), "1.4.3")

    def test_no_entries_keeps_version(self) -> None:
        self.assertEqual(suggest_next_version("1.4.2", []), "1.4.2")

    def test_prefix_prerelease_and_build_are_dropped(self) -> None:
        feat = [CommitEntry("feat", "a")]
        self.assertEqual(suggest_next_version("v0.9.9", feat), "0.10.0")
        self.assertEqual(suggest_next_version(" 1.0.0-rc.1+build.5 ", feat), "1.1.0")

    def test_accepts_any_iterable(self) -> None:
        entries = (entry for entry in [CommitEntry("fix", "a")])
        self.assertEqual(suggest_next_version("0.0.0", entries), "0.0.1")

    def test_invalid_versions_raise_value_error(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "a.b.c", "1.2.3-", None, 123):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                suggest_next_version(bad, [])  # type: ignore[arg-type]

    def test_non_entry_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            suggest_next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestRenderChangelogSection(unittest.TestCase):
    def test_groups_in_order(self) -> None:
        output = render_changelog_section(
            "2.0.0", "2026-12-17", parse_conventional_commits(SUBJECTS)
        )
        self.assertEqual(
            output,
            "## [2.0.0] - 2026-12-17\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- support workspaces\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- handle empty lockfile\n"
            "- **scan:** cache directory walk\n"
            "\n"
            "### Chores\n"
            "\n"
            "- bump tooling\n"
            "- update README\n",
        )

    def test_empty_groups_are_omitted(self) -> None:
        output = render_changelog_section("1.0.1", "2026-01-02", [CommitEntry("fix", "a")])
        self.assertEqual(output, "## [1.0.1] - 2026-01-02\n\n### Fixes\n\n- a\n")

    def test_no_entries(self) -> None:
        output = render_changelog_section("1.0.0", "2026-01-02", [])
        self.assertEqual(output, "## [1.0.0] - 2026-01-02\n\n_No notable changes._\n")

    def test_multiline_text_is_collapsed(self) -> None:
        entry = CommitEntry("feat", "line one\nline two", scope="a\nb")
        output = render_changelog_section("1.0.0", "2026-01-02", [entry])
        self.assertIn("- **a b:** line one line two\n", output)

    def test_is_deterministic(self) -> None:
        entries = parse_conventional_commits(SUBJECTS)
        first = render_changelog_section("2.0.0", "2026-12-17", entries)
        self.assertEqual(first, render_changelog_section("2.0.0", "2026-12-17", list(entries)))
        self.assertEqual(entries, parse_conventional_commits(SUBJECTS))

    def test_invalid_version_raises(self) -> None:
        for bad in ("", "   ", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_changelog_section(bad, "2026-01-02", [])  # type: ignore[arg-type]

    def test_invalid_date_raises(self) -> None:
        for bad in ("", "2026-13-01", "2026-02-30", "20260102", "2026-W01-1", "yesterday", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_changelog_section("1.0.0", bad, [])  # type: ignore[arg-type]

    def test_non_entry_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_changelog_section("1.0.0", "2026-01-02", [{"type": "feat"}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
