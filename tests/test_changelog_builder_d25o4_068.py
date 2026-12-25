import unittest

from repo_ready.changelog_builder_d25o4_068 import (
    SECTIONS,
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(api): add pagination\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add pagination")
        self.assertFalse(commit.breaking)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit("feat: new config format\n\nBody.\n\nBREAKING CHANGE: config.yml is no longer read")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config.yml is no longer read")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tighten auth\n\nBREAKING-CHANGE: tokens expire after 1h")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "tokens expire after 1h")

    def test_footer_text_in_body_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE footers\n\nmention BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): empty scope", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: removed flag"], "2.0.0"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps_shift_down(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat!: c"], "0.5.0"),
            (["docs: d\n\nBREAKING CHANGE: e"], "0.5.0"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.1", commits), expected)

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "Merge branch 'x'"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_preserved_and_parsed_commits_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: x")]), "v1.1.0")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump pytest",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove v1 endpoints",
        "feat: add --json flag",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api): add pagination",
    ]

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        expected = (
            "## 2.0.0 (2026-12-25)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now raise\n"
            "- **api:** remove v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** chore: bump pytest\n"
        )
        self.assertEqual(notes, expected)

    def test_section_order(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS)
        positions = [notes.index(f"### {section}") for section in SECTIONS]
        self.assertEqual(positions, sorted(positions))

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(forward, render_release_notes("2.0.0", list(reversed(self.COMMITS))))

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
