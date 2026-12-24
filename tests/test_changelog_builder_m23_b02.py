import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_m23_b02 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(api): x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "refactor: rename config loader\n"
            "\n"
            "Moves loading into a single module.\n"
            "\n"
            "BREAKING CHANGE: load_config now takes a Path\n"
            "instead of a str.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "load_config now takes a Path instead of a str."
        )
        self.assertIn("Moves loading", commit.body)

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed y")

    def test_footer_note_wins_over_bang_subject(self) -> None:
        commit = parse_commit("feat!: new api\n\nBREAKING CHANGE: old api removed")
        self.assertEqual(commit.breaking_note, "old api removed")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev\n\ndetails")
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Merge branch 'main' into dev")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for header in ("feat:missing space", "feat(): empty scope", "feat: ", ""):
            with self.subTest(header=header):
                self.assertFalse(parse_commit(header).conventional)

    def test_result_is_frozen(self) -> None:
        commit = parse_commit("fix: x")
        self.assertIsInstance(commit, ConventionalCommit)
        with self.assertRaises(FrozenInstanceError):
            commit.type = "feat"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["fix: a"]), "patch")
        self.assertEqual(bump_level(["chore: a", "not conventional"]), None)
        self.assertEqual(bump_level(["fix: a\n\nBREAKING CHANGE: b"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat(x)!: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat!: b"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["chore: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b"]), "0.4.2")
        self.assertEqual(next_version("0.0.3", ["feat(api)!: b"]), "0.1.0")

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): fix typo",
        "fix(parser): handle tabs",
        "Merge pull request #7",
        "feat(cli): add --json flag",
        "feat!: drop python 3.10",
        "fix: x\n\nBREAKING CHANGE: config key renamed",
        "feat: add summary",
        "chore: bump deps",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.10\n"
            "- config key renamed\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- add summary\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs(readme):** fix typo\n"
            "- Merge pull request #7\n"
            "- **chore:** bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.COMMITS)
        self.assertEqual(first, render_release_notes("1.0.0", list(self.COMMITS)))

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
