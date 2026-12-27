import unittest

from repo_ready.changelog_builder_d27o9b_171 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(parse_commit("fix: handle empty input"), Commit(subject="handle empty input", type="fix"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config loader\n\nLonger body.\n\nBREAKING CHANGE: config files must be YAML"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be YAML")
        self.assertEqual(commit.subject, "new config loader")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_must_be_uppercase(self) -> None:
        self.assertFalse(parse_commit("fix: tweak\n\nbreaking change: nope").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(subject="Update README"))
        self.assertFalse(commit.conventional)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestVersions(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "x.y.z"):
            with self.assertRaises(ValueError):
                parse_version(bad)

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level([parse_commit("docs: typo"), parse_commit("WIP")]))
        self.assertEqual(bump_level([parse_commit("fix: a")]), "patch")
        self.assertEqual(bump_level([parse_commit("fix: a"), parse_commit("feat: b")]), "minor")
        self.assertEqual(bump_level([parse_commit("feat: b"), parse_commit("chore!: c")]), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING CHANGE: c"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["feat(cli)!: d"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat!: c"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["fix: x\n\nBREAKING CHANGE: y"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Merge branch 'main'"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(io): close file handles",
        "Merge branch 'main'",
        "feat(cli): add --json flag",
        "feat: config loader\n\nBREAKING CHANGE: config files must be YAML",
        "feat: streaming output",
        "refactor(api)!: drop v1 endpoints",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- config files must be YAML\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- streaming output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close file handles\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
            "- Merge branch 'main'\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(self.MESSAGES)),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(render_release_notes("1.0.1", ["fix: a"]), "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


if __name__ == "__main__":
    unittest.main()
