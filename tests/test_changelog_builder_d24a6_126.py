import unittest

from repo_ready.changelog_builder_d24a6_126 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support nested scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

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
            "BREAKING CHANGE: the `legacy` key is no longer read\n"
            "  and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `legacy` key is no longer read and must be migrated.")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: tweak\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): ", "Merge branch 'main'\n\nBREAKING CHANGE: x", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertIsNone(commit.scope)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def commits(self, *messages: str) -> list[Commit]:
        return [parse_commit(message) for message in messages]

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", self.commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("v1.2.3", self.commits("feat: b", "chore!: c")), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = self.commits("fix: a\n\nBREAKING CHANGE: removed flag")
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_pre_1_0_bumps_shift_down(self) -> None:
        self.assertEqual(next_version("0.4.2", self.commits("feat!: big")), "0.5.0")
        self.assertEqual(next_version("0.4.2", self.commits("feat: small")), "0.4.3")
        self.assertEqual(next_version("0.4.2", self.commits("fix: tiny")), "0.4.3")
        self.assertEqual(bump_level(self.commits("feat!: big"), pre_1_0=True), "minor")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = self.commits("docs: readme", "Update README", "chore(ci): bump")
        self.assertIsNone(bump_level(commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs(readme): fix typo",
        "fix(cli): exit code on error",
        "Update dependencies",
        "feat: add --json flag",
        "feat(api)!: remove v1",
        "fix: crash\n\nBREAKING CHANGE: config path moved",
        "feat(cli): colour output",
        "chore: tidy",
    ]

    def test_grouped_and_ordered(self) -> None:
        release = build_release("1.4.0", self.MESSAGES, date="2026-12-24")
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(
            release.notes,
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- **api:** remove v1\n"
            "- config path moved\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** colour output\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore:** tidy\n"
            "- **docs(readme):** fix typo\n"
            "- Update dependencies\n",
        )

    def test_output_independent_of_input_order(self) -> None:
        commits = [parse_commit(message) for message in self.MESSAGES]
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            render_release_notes("2.0.0", list(reversed(commits))),
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: one")])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")
        self.assertEqual(render_release_notes("1.0.1", []), "## 1.0.1\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
