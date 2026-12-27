import unittest

from repo_ready.changelog_builder_d27o9b_032 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n"
            "\n"
            "Loads YAML as well as TOML.\n"
            "\n"
            "BREAKING CHANGE: the `config` key is now\n"
            "required in every file\n"
            "Reviewed-by: Alex\n"
            "Refs #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes, ("the `config` key is now required in every file",)
        )
        self.assertEqual(commit.body, "Loads YAML as well as TOML.")

    def test_hyphenated_breaking_footer_in_separate_paragraph(self) -> None:
        commit = parse_commit(
            "fix: tighten validation\n\nBREAKING-CHANGE: rejects blank names\n\nSigned-off-by: Sam"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("rejects blank names",))
        self.assertEqual(commit.body, "")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: thing\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit(
            "fix: thing\n\nBREAKING CHANGE: mentioned here\nbut followed by body\n\nMore body text."
        )
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message.split("\n")[0].strip())


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (("fix: a",), "1.2.3", "1.2.4", "patch"),
            (("fix: a", "feat(ui): b"), "1.2.3", "1.3.0", "minor"),
            (("fix: a", "feat!: b"), "1.2.3", "2.0.0", "major"),
            (("chore: a\n\nBREAKING CHANGE: c",), "1.2.3", "2.0.0", "major"),
        ]
        for messages, base, expected, level in cases:
            with self.subTest(messages=messages):
                commits = _parse_all(*messages)
                self.assertEqual(bump_level(base, commits), level)
                self.assertEqual(next_version(base, commits), expected)

    def test_pre_1_0_bumps_shift_down(self) -> None:
        cases = [
            (("fix: a",), "0.4.1", "0.4.2"),
            (("feat: a",), "0.4.1", "0.4.2"),
            (("feat(core)!: a",), "0.4.1", "0.5.0"),
            (("docs: a\n\nBREAKING CHANGE: b",), "0.0.3", "0.1.0"),
        ]
        for messages, base, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version(base, _parse_all(*messages)), expected)

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = _parse_all("docs: typo", "Update README")
        self.assertIsNone(bump_level("1.0.0", commits))
        self.assertEqual(next_version("v1.0.0", commits), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.0", "1.0.0-rc.1", "01.0.0", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        commits = _parse_all(
            "chore(deps): bump lib",
            "fix(cli): exit code on error",
            "Update README",
            "feat: add --json flag",
            "feat(api)!: rename endpoints",
            "fix: crash\n\nBREAKING CHANGE: removes --legacy",
        )
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- removes --legacy\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore(deps): bump lib\n"
            "- Update README\n",
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_deterministic(self) -> None:
        messages = ("feat: a", "fix: b", "docs: c")
        first = render_release_notes("1.1.0", _parse_all(*messages))
        second = render_release_notes("1.1.0", _parse_all(*messages))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
