import unittest

from repo_ready.changelog_builder_d27o9a_068 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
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
            "feat: new config loader\n"
            "\n"
            "Reads TOML now.\n"
            "\n"
            "BREAKING CHANGE: the JSON config format\n"
            "is no longer supported.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the JSON config format is no longer supported."
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: renamed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "renamed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "fix:missing space",
            "feat(): empty scope",
            "update readme\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'main'\n\nbody").subject, "Merge branch 'main'")


class NextVersionTests(unittest.TestCase):
    def _commits(self, *messages: str) -> list[Commit]:
        return [parse_commit(m) for m in messages]

    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", self._commits(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat(api)!: b"], "0.5.0"),
            (["docs: d\n\nBREAKING CHANGE: moved"], "0.5.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", self._commits(*messages)), expected)

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = self._commits("docs: typo", "Merge branch 'x'")
        self.assertIsNone(bump_level(commits))
        self.assertEqual(next_version("v1.0.0", commits), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = [
        "Merge pull request #7",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "docs(readme): update usage",
        "feat: add --json flag",
        "feat(api)!: remove legacy endpoint\n\nBREAKING CHANGE: use /v2 instead",
        "fix: crash on empty file",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **feat(api):** remove legacy endpoint\n"
        "  - use /v2 instead\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Merge pull request #7\n"
        "- **docs(readme):** update usage\n"
    )

    def test_grouped_markdown(self) -> None:
        version, notes = build_release("1.4.0", self.MESSAGES)
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_is_independent_of_commit_order(self) -> None:
        _, notes = build_release("1.4.0", list(reversed(self.MESSAGES)))
        self.assertEqual(notes, self.EXPECTED)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
