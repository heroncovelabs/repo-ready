import unittest

from repo_ready.changelog_builder_d25o5_020 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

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
            "and `environment` replaces it\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the `env` key was removed and `environment` replaces it",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_footer_text_in_body_line_must_start_line(self) -> None:
        commit = parse_commit("docs: mention that a BREAKING CHANGE: footer exists")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["chore: deps\n\nBREAKING CHANGE: requires Python 3.12"]
        self.assertEqual(next_version("2.5.1", commits), "3.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        commits = ["docs: typo", "Update README"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: redesign"]), "0.5.0")
        footer = "fix: x\n\nBREAKING CHANGE: y"
        self.assertEqual(next_version("0.0.3", [footer]), "0.1.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat(cli): flag")]
        self.assertEqual(next_version("1.0.0", commits), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(io): close file handles",
        "feat: add export command",
        "Merge pull request #7",
        "feat(api)!: rename endpoints",
        "fix: off-by-one\n\nBREAKING CHANGE: indices now start at 1",
        "feat(cli): add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- indices now start at 1\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- add export command\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close file handles\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- docs: update guide\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-01-02"), expected
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: bug"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- bug\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )

    def test_accepts_parsed_commits(self) -> None:
        commit = ConventionalCommit(header="feat: x", subject="x", type="feat")
        self.assertIn("### Features\n\n- x\n", render_release_notes("1.1.0", [commit]))


if __name__ == "__main__":
    unittest.main()
