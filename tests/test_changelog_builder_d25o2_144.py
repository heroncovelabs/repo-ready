import unittest

from repo_ready.changelog_builder_d25o2_144 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_subject_is_trimmed(self) -> None:
        self.assertEqual(parse_commit("fix:   extra spaces").subject, "extra spaces")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_breaking_bang(self) -> None:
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
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `extends` key\n"
            "  is no longer supported\n"
            "Refs: #123\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `extends` key\nis no longer supported"
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed y")

    def test_footer_text_in_body_line_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nMentions BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "update readme",
            "feat:missing space",
            "feat(scope: unclosed",
            "feat: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.subject, message.strip())
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class NextVersionTest(unittest.TestCase):
    def commits(self, *messages: str) -> list[Commit]:
        return [parse_commit(message) for message in messages]

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(self.commits("docs: x", "chore: y", "wip")))
        self.assertEqual(bump_level(self.commits("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(self.commits("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(self.commits("feat: a", "chore!: b")), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", self.commits("feat: a")), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", self.commits("fix: a\n\nBREAKING CHANGE: b")),
            "2.0.0",
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", self.commits("fix: a")), "0.4.2")
        self.assertEqual(next_version("0.4.1", self.commits("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.1", self.commits("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.0.3", self.commits("fix: a\n\nBREAKING CHANGE: b")),
            "0.1.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.2.3", self.commits("docs: a")), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix: crash on empty file",
        "Merge pull request #7",
        "feat(cli): add --json flag",
        "feat(api)!: remove legacy endpoint",
        "fix(parser): unicode handling\n\nBREAKING CHANGE: tokens are now NFC\n"
        "normalized",
        "feat: colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        commits = [parse_commit(message) for message in self.MESSAGES]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy endpoint\n"
            "- **parser:** unicode handling\n"
            "  tokens are now NFC\n"
            "  normalized\n"
            "\n"
            "### Features\n"
            "\n"
            "- colour output\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **chore(deps):** bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        commits = [parse_commit(message) for message in self.MESSAGES]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(reversed(commits))),
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


class BuildReleaseTest(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", ["feat(ui)!: new layout", "fix: typo"])
        self.assertEqual(release.version, "0.10.0")
        self.assertTrue(release.notes.startswith("## 0.10.0\n\n### Breaking Changes"))
        self.assertIn("- **ui:** new layout", release.notes)
        self.assertIn("### Bug Fixes\n\n- typo", release.notes)


if __name__ == "__main__":
    unittest.main()
