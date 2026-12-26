import unittest

from repo_ready.changelog_builder_d25o6a_144 import (
    ConventionalCommit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.header, "refactor(api)!: drop v1 routes")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n\n"
            "Reads TOML now.\n\n"
            "BREAKING CHANGE: the YAML loader was removed\n"
            "and its options ignored.\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the YAML loader was removed and its options ignored.")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_footer_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("BREAKING CHANGE: not a header type")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): empty scope", "feat: ", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["docs: d", "feat(x): e\n\nBREAKING CHANGE: f"]), "2.0.0")

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "Merge branch 'x'"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_one_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.4", ["feat!: new api"]), "0.4.0")
        self.assertEqual(next_version("0.3.4", ["fix: x\n\nBREAKING CHANGE: y"]), "0.4.0")

    def test_pre_one_zero_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.4", ["feat: thing"]), "0.4.0")
        self.assertEqual(next_version("0.3.4", ["fix: thing"]), "0.3.5")
        self.assertEqual(next_version("0.0.1", ["fix: thing"]), "0.0.2")

    def test_v_prefix_is_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: x"]), "v1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: x"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add search",
        "feat!: remove legacy flag",
        "fix: crash on start\n\nBREAKING CHANGE: config path moved",
        "feat: dark mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n\n"
            "### Breaking Changes\n\n"
            "- crash on start\n"
            "  - config path moved\n"
            "- remove legacy flag\n\n"
            "### Features\n\n"
            "- **api:** add search\n"
            "- dark mode\n\n"
            "### Bug Fixes\n\n"
            "- **cli:** exit code on error\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- chore(deps): bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02"), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.MESSAGES),
            render_release_notes("1.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: one"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildChangelog(unittest.TestCase):
    def test_version_and_notes(self) -> None:
        version, notes = build_changelog("0.9.1", ["feat(ui): menu", "fix: typo"])
        self.assertEqual(version, "0.10.0")
        self.assertTrue(notes.startswith("## 0.10.0\n"))
        self.assertIn("- **ui:** menu", notes)

    def test_accepts_generators(self) -> None:
        version, notes = build_changelog("1.0.0", (m for m in ["fix: a"]))
        self.assertEqual(version, "1.0.1")
        self.assertIn("- a", notes)


if __name__ == "__main__":
    unittest.main()
