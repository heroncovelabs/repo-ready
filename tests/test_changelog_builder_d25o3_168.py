import unittest

from repo_ready.changelog_builder_d25o3_168 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        expected = Commit(type="fix", scope=None, subject="handle empty input")
        self.assertEqual(commit, expected)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key was renamed\n"
            "to `roots`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `paths` key was renamed to `roots`."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nNo BREAKING CHANGE: here")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        messages = ("Merge branch 'main'", "fix:missing space", "feat(): no scope", "")
        for message in messages:
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")


class TestVersioning(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_bump_without_releasable_commits(self) -> None:
        commits = ["docs: readme", "chore(ci): cache", "Merge pull request #1"]
        self.assertIsNone(bump_level("1.2.3", commits))
        self.assertEqual(next_version("v1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: removed flag"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat(api)!: a"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: x")]), "2.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "feat(api)!: drop v1 routes",
        "fix: crash\n\nBREAKING CHANGE: config file is now required",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-31")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1 routes (feat)\n"
            "- config file is now required (fix)\n"
            "\n"
            "### Features\n"
            "\n"
            "- **parser:** support arrays\n"
            "- add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps (chore)\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: one"])
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
