import unittest

from repo_ready.changelog_builder_d25o6a_196 import (
    ConventionalCommit,
    build_release,
    bump_level,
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
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML instead of INI.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_text_in_body_line_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nThis mentions BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "fix stuff", "feat:missing space", "(scope): no type", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)


class TestNextVersion(unittest.TestCase):
    def _commits(self, *messages: str) -> list[ConventionalCommit]:
        return [parse_commit(message) for message in messages]

    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(self._commits("docs: readme", "Merge branch")))
        self.assertEqual(bump_level(self._commits("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(self._commits("fix: a", "feat: b", "fix: c")), "minor")
        self.assertEqual(bump_level(self._commits("feat: a", "chore!: b")), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", self._commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", self._commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", self._commits("feat: a\n\nBREAKING CHANGE: b")), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", self._commits("docs: a", "random commit")), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", self._commits("feat(api)!: rework")), "0.5.0")
        self.assertEqual(next_version("0.0.3", self._commits("fix: a\n\nBREAKING CHANGE: b")), "0.1.0")

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", self._commits("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", self._commits("fix: a")), "0.4.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "1.2.3-rc.1", "x"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(api)!: remove legacy endpoint",
        "feat: add export",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        version, notes = build_release("1.4.0", self.MESSAGES)
        self.assertEqual(version, "2.0.0")
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now raise\n"
            "- **api:** remove legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **deps:** bump lib\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        commits = [parse_commit(message) for message in self.MESSAGES]
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            render_release_notes("2.0.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: one")])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
