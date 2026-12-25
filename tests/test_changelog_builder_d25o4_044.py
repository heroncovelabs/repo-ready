import unittest

from repo_ready.changelog_builder_d25o4_044 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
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
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites config handling.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key was renamed\n"
            "to `roots`.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("the `paths` key was renamed to `roots`.",))

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("y",))

    def test_breaking_text_in_body_line_is_not_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        self.assertFalse(parse_commit("Merge branch\n\nBREAKING CHANGE: no").breaking)


class NextVersionTest(unittest.TestCase):
    def bump(self, base: str, *messages: str) -> str:
        return next_version(base, [parse_commit(message) for message in messages])

    def test_stable_bumps(self) -> None:
        self.assertEqual(self.bump("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(self.bump("1.2.3", "fix: a", "feat: b"), "1.3.0")
        self.assertEqual(self.bump("1.2.3", "feat: b", "chore!: c"), "2.0.0")
        self.assertEqual(self.bump("1.2.3", "fix: a\n\nBREAKING CHANGE: d"), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(self.bump("0.4.2", "fix: a"), "0.4.3")
        self.assertEqual(self.bump("0.4.2", "feat: b"), "0.4.3")
        self.assertEqual(self.bump("0.4.2", "feat!: c"), "0.5.0")
        self.assertEqual(self.bump("0.4.2", "fix: a\n\nBREAKING CHANGE: d"), "0.5.0")
        self.assertEqual(self.bump("0.0.0", "feat: first"), "0.0.1")

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(self.bump("1.2.3", "docs: readme", "Update CI"), "1.2.3")
        self.assertEqual(self.bump("0.3.1"), "0.3.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = [
        "fix(cli): exit code on error",
        "Update README",
        "feat: add --json flag",
        "docs(api): clarify limits",
        "feat(api)!: remove legacy endpoint",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): colour output",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking changes\n"
        "\n"
        "- **api:** remove legacy endpoint\n"
        "- empty files now raise\n"
        "\n"
        "### Features\n"
        "\n"
        "- **cli:** colour output\n"
        "- add --json flag\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other changes\n"
        "\n"
        "- Update README\n"
        "- docs(api): clarify limits\n"
    )

    def test_grouped_notes(self) -> None:
        release = build_release("1.4.0", self.MESSAGES)
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.notes, self.EXPECTED)

    def test_output_independent_of_commit_order(self) -> None:
        reordered = build_release("1.4.0", list(reversed(self.MESSAGES)))
        self.assertEqual(reordered.notes, self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
