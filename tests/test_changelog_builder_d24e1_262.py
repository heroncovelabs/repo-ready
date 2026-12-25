import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d24e1_262 import (
    SECTIONS,
    Commit,
    bump_level,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support tables\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support tables")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the old YAML keys\n"
            "are no longer read\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the old YAML keys are no longer read")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output differs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output differs")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: x").subject = "y"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["feat!: x", "fix: y"]), "major")
        self.assertEqual(bump_level(["feat: x", "fix: y"]), "minor")
        self.assertEqual(bump_level(["fix: y", "docs: z"]), "patch")
        self.assertIsNone(bump_level(["docs: z", "Update README"]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: y"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix: y"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: y\n\nBREAKING CHANGE: z"]), "2.0.0")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: y\n\nBREAKING CHANGE: z"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: y"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: x"]), "0.1.0")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.2", ["chore: deps", "Update README"]), "0.4.2")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: y"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): exit code on failure",
        "feat(parser): support tables",
        "Update README",
        "feat: add --json flag",
        "fix: crash on empty file",
        "feat(api)!: remove v1 endpoints",
        "refactor(core): split module\n\nBREAKING CHANGE: Engine moved to core.engine",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** remove v1 endpoints\n"
        "- **core:** split module\n"
        "  - Engine moved to core.engine\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support tables\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on failure\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- bump deps\n"
    )

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_section_order(self) -> None:
        self.assertEqual(SECTIONS, ("Breaking Changes", "Features", "Bug Fixes", "Other Changes"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes("2.0.0", self.MESSAGES[::-1], date="2026-01-02")
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: y"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- y\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_changelog(self) -> None:
        version, notes = build_changelog("1.4.0", self.MESSAGES, date="2026-01-02")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_build_changelog_zero_major(self) -> None:
        version, notes = build_changelog("0.3.1", ["feat(ui): dark mode"])
        self.assertEqual(version, "0.3.2")
        self.assertEqual(notes, "## 0.3.2\n\n### Features\n\n- **ui:** dark mode\n")


if __name__ == "__main__":
    unittest.main()
