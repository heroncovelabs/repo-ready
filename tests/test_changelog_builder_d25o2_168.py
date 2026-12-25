import unittest

from repo_ready.changelog_builder_d25o2_168 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support unicode\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support unicode")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config keys are now\n"
            "snake_case\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now snake_case")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.type, "")
        self.assertEqual(commit.subject, "Merge branch 'main'")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:typo").conventional)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), "major")
        self.assertEqual(bump_level(["chore: a", "Update README"]), None)

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.1.0")

    def test_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["docs: a", "wip"]), "v1.0.0")

    def test_prefix_preserved_and_parsed_commits_accepted(self) -> None:
        commit = parse_commit("feat: a")
        self.assertEqual(next_version("v2.1.0", [commit]), "v2.2.0")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "fix(cli): exit code on error",
        "Update contributors list",
        "feat: add --json flag",
        "docs(readme): fix typo",
        "feat(parser)!: drop python 3.10",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api): pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **parser:** drop python 3.10\n"
            "- empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** pagination\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs(readme):** fix typo\n"
            "- Update contributors list\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS, date="2026-01-02"), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
