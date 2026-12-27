import unittest

from repo_ready.changelog_builder_d27n2_018 import (
    ParsedCommit,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_parses_type_and_subject(self) -> None:
        self.assertEqual(parse_commit("fix: handle empty lockfile"), ParsedCommit("fix", "handle empty lockfile"))

    def test_parses_scope_and_lowercases_type(self) -> None:
        commit = parse_commit("Feat(cli): add --json flag")
        self.assertEqual(commit, ParsedCommit("feat", "add --json flag", scope="cli"))
        self.assertEqual(commit.group, "Features")

    def test_blank_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("fix( ): tidy").scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.group, "Breaking Changes")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key\n"
            "  is now required\n"
            "Reviewed-by: someone\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now required")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed y")

    def test_breaking_text_in_body_prose_is_ignored(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, ParsedCommit(None, "Merge branch 'main'"))
        self.assertFalse(commit.is_conventional)
        self.assertEqual(commit.group, "Other Changes")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertIsNone(parse_commit("fix:no space").type)

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n")

    def test_parse_commits_skips_empty_messages(self) -> None:
        self.assertEqual(parse_commits(["fix: a", "", "docs: b"]), [ParsedCommit("fix", "a"), ParsedCommit("docs", "b")])


class TestNextVersion(unittest.TestCase):
    def bump(self, base: str, *messages: str) -> str:
        return next_version(base, parse_commits(messages))

    def test_stable_bumps(self) -> None:
        self.assertEqual(self.bump("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(self.bump("1.2.3", "fix: a", "feat: b"), "1.3.0")
        self.assertEqual(self.bump("v1.2.3", "feat: b", "chore!: c"), "2.0.0")
        self.assertEqual(self.bump("1.2.3", "feat: b\n\nBREAKING CHANGE: gone"), "2.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(self.bump("0.4.2", "feat!: b"), "0.5.0")
        self.assertEqual(self.bump("0.4.2", "fix: a\n\nBREAKING CHANGE: gone"), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(self.bump("0.4.2", "feat: b"), "0.5.0")
        self.assertEqual(self.bump("0.4.2", "fix: a"), "0.4.3")
        self.assertEqual(self.bump("0.0.1", "fix: a"), "0.0.2")

    def test_no_bump_for_other_or_non_conventional_commits(self) -> None:
        self.assertEqual(self.bump("1.2.3", "docs: a", "Update README"), "1.2.3")
        self.assertEqual(self.bump("1.2.3"), "1.2.3")

    def test_invalid_base_version_raises(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = parse_commits(
            [
                "docs: update README",
                "fix(scan): handle symlinks",
                "Merge pull request #1",
                "feat(cli): add --json flag",
                "feat: support workspaces\n\nBREAKING CHANGE: config moved",
                "perf: cache walk",
            ]
        )
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            "## 1.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- support workspaces\n"
            "  - config moved\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **scan:** handle symlinks\n"
            "- cache walk\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update README\n"
            "- Merge pull request #1\n",
        )

    def test_is_deterministic(self) -> None:
        commits = parse_commits(["fix: a", "feat: b", "chore: c"])
        self.assertEqual(render_release_notes("0.2.0", commits), render_release_notes("0.2.0", list(commits)))

    def test_empty_release(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No notable changes._\n")


if __name__ == "__main__":
    unittest.main()
