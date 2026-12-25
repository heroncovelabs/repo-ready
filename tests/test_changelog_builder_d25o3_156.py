import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o3_156 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(
            commit,
            ConventionalCommit(
                type="feat",
                scope=None,
                subject="add login",
                breaking=False,
                breaking_note=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nLonger body text.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking_with_subject_as_note(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 routes")

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config\n\nBody.\n\nBREAKING CHANGE: config file renamed\nto repo.toml\nRefs: #12"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config file renamed to repo.toml")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_footer_note_wins_over_bang(self) -> None:
        commit = parse_commit("feat!: subject\n\nBREAKING CHANGE: details")
        self.assertEqual(commit.breaking_note, "details")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis mentions BREAKING CHANGE: inline.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "feat(): empty scope", "", "fix: "):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertEqual(commit.subject, "Merge branch main")
        self.assertFalse(commit.breaking)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("feat: x").type = "fix"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_level(self) -> None:
        def parse(*messages):
            return [parse_commit(message) for message in messages]

        self.assertEqual(bump_level(parse("fix: a", "feat!: b")), MAJOR)
        self.assertEqual(bump_level(parse("fix: a", "feat: b")), MINOR)
        self.assertEqual(bump_level(parse("docs: a", "fix: b")), PATCH)
        self.assertIsNone(bump_level(parse("docs: a", "chore: b", "WIP")))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat(core)!: a"]), "0.1.0")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("v0.3.0", []), "0.3.0")

    def test_accepts_parsed_commits_and_v_prefix(self) -> None:
        self.assertEqual(next_version("v2.0.0", [parse_commit("feat(ui): x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump pytest",
        "fix: crash on empty file",
        "Update README",
        "feat(cli): add --json flag",
        "feat: support globs",
        "fix(api)!: rename endpoint",
        "docs: explain config\n\nBREAKING CHANGE: config key renamed",
    ]

    def test_grouped_sections_in_order(self) -> None:
        expected = (
            "## 1.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- config key renamed\n"
            "- **api:** rename endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- support globs\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** chore: bump pytest\n"
        )
        self.assertEqual(render_release_notes("1.0.0", self.COMMITS), expected)

    def test_output_is_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
