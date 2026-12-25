import unittest

from repo_ready.changelog_builder_d24e1_089 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.is_conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader from scratch.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key\n"
            "  is now required\n"
            "Refs: #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now required")
        self.assertEqual(commit.subject, "new config loader")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_text_outside_footer_is_ignored(self) -> None:
        commit = parse_commit(
            "docs: explain markers\n\nBREAKING CHANGE: example only\n\nReviewed-by: Sam"
        )
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat(): empty scope",
            "fix:missing space",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.is_conventional)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: a", "fix!: b"], "2.0.0"),
            (["chore: a\n\nBREAKING CHANGE: b"], "2.0.0"),
            (["docs: a", "Merge branch 'main'"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", parse_all(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: a"], "0.4.2"),
            (["feat!: a"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
            (["chore: a"], "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", parse_all(*messages)), expected)

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v0.0.9", parse_all("fix: a")), "0.0.10")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "fix(cli): exit code on error",
        "chore: bump deps",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "refactor(api)!: drop v1 endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", parse_all(*self.MESSAGES))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- empty files now raise\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        commits = parse_all(*self.MESSAGES)
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            render_release_notes("2.0.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", parse_all("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
