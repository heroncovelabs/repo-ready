import unittest

from repo_ready.changelog_builder_d25o4_108 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_case_insensitive(self) -> None:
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
            "BREAKING CHANGE: the `env` key was removed\n"
            "  and replaced by `environment`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the `env` key was removed and replaced by `environment`.",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "fix typo",
            "feat:missing space",
            "feat(): empty scope",
            "Update README\n\nBREAKING CHANGE: ignored",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0])

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(["docs: readme", "chore: deps", "wip"]))
        self.assertEqual(bump_level(["docs: x", "perf: faster"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "Merge branch"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: drop v1"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["chore: x"]), "0.4.2")
        self.assertEqual(next_version("0.0.1", ["feat!: reset"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Merge pull request #7",
        "feat(api)!: remove legacy endpoint",
        "fix: config loading\n\nBREAKING CHANGE: `env` key renamed",
        "feat: add --json flag",
        "fix(cli): crash on empty args",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-31)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- config loading — `env` key renamed\n"
        "- **api:** remove legacy endpoint\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** crash on empty args\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Merge pull request #7\n"
        "- docs: update guide\n"
    )

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-31")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_independent_of_input_order(self) -> None:
        notes = render_release_notes("2.0.0", reversed(self.COMMITS), date="2026-01-31")
        self.assertEqual(notes, self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.4.3", ["fix(io): flush buffer"]),
            "## 0.4.3\n\n### Bug Fixes\n\n- **io:** flush buffer\n",
        )


if __name__ == "__main__":
    unittest.main()
