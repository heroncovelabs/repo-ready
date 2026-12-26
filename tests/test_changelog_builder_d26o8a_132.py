import unittest

from repo_ready.changelog_builder_d26o8a_132 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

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
            "BREAKING CHANGE: the old `.cfg` files\n"
            "are no longer read\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the old `.cfg` files are no longer read"
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: renamed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "renamed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)

    def test_non_conventional_keeps_first_line_as_subject(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit.subject, "Merge branch 'main'")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), "major")
        self.assertIsNone(bump_level(["docs: a", "chore: b", "Random"]))
        self.assertIsNone(bump_level([]))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(cli): a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["docs: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.2", ["chore: a", "WIP"]), "0.4.2")
        self.assertEqual(next_version("2.0.0", []), "2.0.0")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.0.0", ["Fix the bug", "feat:x"]), "1.0.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json flag",
        "feat!: drop python 3.8",
        "fix: crash on empty file",
        "feat(api): new endpoint\n\nBREAKING CHANGE: auth header required",
        "feat: colour output",
        "docs: clarify usage",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- drop python 3.8\n"
        "- **api:** new endpoint — auth header required\n"
        "\n"
        "### Features\n"
        "\n"
        "- colour output\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- **docs:** clarify usage\n"
        "- **chore(deps):** bump lib\n"
    )

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_is_independent_of_input_order(self) -> None:
        reversed_notes = render_release_notes(
            "2.0.0", list(reversed(self.COMMITS)), date="2026-01-02"
        )
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\n_No changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
