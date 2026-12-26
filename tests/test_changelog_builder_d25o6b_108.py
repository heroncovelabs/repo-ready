import unittest

from repo_ready.changelog_builder_d25o6b_108 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_conventional_commit(self) -> None:
        commit = parse_commit("feat: add login page")
        self.assertEqual(commit, Commit(subject="add login page", type="feat"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nDetails here.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: config keys are now\n"
            "  snake_case\n"
            "Refs #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now snake_case")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_other_footers_are_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nRefs: #12\nReviewed-by: Bob")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "feat add thing",
            "feat:missing space",
            "fix(): empty scope",
            "feat: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Update stuff")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


def _commits(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _commits(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat(api)!: c"], "0.5.0"),
            (["docs: d\n\nBREAKING CHANGE: moved"], "0.5.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", _commits(*messages)), expected)

    def test_no_release_impact_keeps_version(self) -> None:
        commits = _commits("docs: readme", "chore(deps): bump", "Merge branch 'x'")
        self.assertEqual(next_version("v1.0.0", commits), "1.0.0")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Merge pull request #7",
        "fix(cli): exit code on error",
        "docs: update readme",
        "feat(api): add search endpoint",
        "feat: dark mode",
        "fix(api)!: rename id field\n\nBREAKING CHANGE: use `uid` instead of `id`",
        "feat(auth)!: require tokens",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        expected = (
            "## 2.0.0\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- **api:** rename id field — use `uid` instead of `id`\n"
            "- **auth:** require tokens\n"
            "\n"
            "### Features\n"
            "\n"
            "- dark mode\n"
            "- **api:** add search endpoint\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- docs: update readme\n"
        )
        self.assertEqual(notes, expected)

    def test_output_independent_of_commit_order(self) -> None:
        commits = _commits(*self.MESSAGES)
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _commits("fix: one"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        notes = render_release_notes("1.0.0", [])
        self.assertEqual(notes, "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", ["feat: x", "fix(core)!: y"])
        self.assertEqual(version, "0.10.0")
        self.assertTrue(notes.startswith("## 0.10.0\n"))
        self.assertLess(notes.index("BREAKING CHANGES"), notes.index("Features"))


if __name__ == "__main__":
    unittest.main()
