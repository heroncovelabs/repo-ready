import unittest

from repo_ready.changelog_builder_d25o6b_120 import (
    ConventionalCommit,
    build_changelog,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.is_conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now required\n"
            "and must be a list.\n"
            "Refs: #123\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.subject, "new config loader")
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now required and must be a list."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output format changed")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(scope: unclosed", "WIP\n\nfeat: body"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.is_conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0])

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


def commits(*messages: str) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(determine_bump(commits("docs: x", "fix: y")), "patch")
        self.assertEqual(determine_bump(commits("fix: y", "feat: z")), "minor")
        self.assertEqual(determine_bump(commits("feat: z", "chore!: w")), "major")
        self.assertIsNone(determine_bump(commits("docs: x", "Random message")))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", commits("perf: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", commits("fix: a", "feat(cli): b")), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", commits("feat: b", "fix: c\n\nBREAKING CHANGE: gone")), "2.0.0"
        )

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", commits("feat!: redesign")), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", commits("fix: x\n\nBREAKING CHANGE: removed flag")), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", commits("feat: add")), "0.5.0")
        self.assertEqual(next_version("0.4.2", commits("fix: patch")), "0.4.3")
        self.assertEqual(next_version("0.0.1", commits("fix: patch")), "0.0.2")

    def test_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("v2.0.0", commits("docs: readme", "Merge branch x")), "2.0.0")
        self.assertEqual(next_version("2.0.0", []), "2.0.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(io): close file handles",
        "Tidy up whitespace",
        "feat: add export command",
        "feat(api)!: remove legacy endpoint",
        "fix: retry on timeout\n\nBREAKING CHANGE: default timeout is now 5s",
        "feat(cli): colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        version, notes = build_changelog("1.4.0", self.MESSAGES, release_date="2026-12-26")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy endpoint\n"
            "- default timeout is now 5s\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export command\n"
            "- **cli:** colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close file handles\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore(deps):** bump lib\n"
            "- Tidy up whitespace\n",
        )

    def test_deterministic(self) -> None:
        first = build_changelog("0.3.0", self.MESSAGES)
        second = build_changelog("0.3.0", list(self.MESSAGES))
        self.assertEqual(first, second)
        self.assertEqual(first[0], "0.4.0")
        self.assertTrue(first[1].startswith("## 0.4.0\n\n### Breaking Changes\n"))

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", commits("fix: one"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
