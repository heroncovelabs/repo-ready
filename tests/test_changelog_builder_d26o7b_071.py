import unittest

from repo_ready.changelog_builder_d26o7b_071 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "BREAKING CHANGE: the old YAML keys are\n"
            "no longer read.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the old YAML keys are no longer read."
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: env var renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "env var renamed")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main'",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_footer_is_ignored(self) -> None:
        commit = parse_commit("Rewrite everything\n\nBREAKING CHANGE: all of it")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class NextVersionTest(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["feat: b\n\nBREAKING CHANGE: gone"], "2.0.0"),
            (["docs: a", "Update README"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", messages), expected)

    def test_pre_one_zero_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1"),
            (["feat: a"], "0.4.1"),
            (["feat!: a"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: renamed"], "0.5.0"),
            (["chore: a"], "0.4.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.0", messages), expected)

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.7", ["feat(api)!: x"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = [
        "docs(readme): fix typo",
        "fix(parser): handle tabs",
        "Update CI config",
        "feat(cli): add --json flag",
        "feat: config format\n\nBREAKING CHANGE: old keys removed",
        "feat(api): pagination",
        "refactor(core)!: drop python 3.10",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- config format\n"
        "  - old keys removed\n"
        "- **core:** drop python 3.10\n"
        "\n"
        "### Features\n"
        "\n"
        "- **api:** pagination\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update CI config\n"
        "- docs(readme): fix typo\n"
    )

    def test_grouped_markdown(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02"),
            self.EXPECTED,
        )

    def test_output_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", reversed(self.MESSAGES), "2026-01-02"),
            self.EXPECTED,
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_build_release(self) -> None:
        version, notes = build_release("0.4.0", iter(["feat(cli): add flag"]))
        self.assertEqual(version, "0.4.1")
        self.assertEqual(notes, "## 0.4.1\n\n### Features\n\n- **cli:** add flag\n")


if __name__ == "__main__":
    unittest.main()
