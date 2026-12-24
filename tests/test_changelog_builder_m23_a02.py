import unittest

from repo_ready.changelog_builder_m23_a02 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(api): add endpoint").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must be YAML\n"
            "and live in the project root.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "config files must be YAML and live in the project root.",
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: env var renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "env var renamed")

    def test_breaking_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat(): empty scope",
            "feat:missing space",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)

    def test_non_conventional_keeps_first_line(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit.subject, "Merge branch 'main'")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1"),
            (["feat: a"], "0.4.1"),
            (["feat!: a"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.0", _parse_all(*messages)), expected)

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = _parse_all("docs: typo", "chore(ci): bump", "Random commit")
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", _parse_all("feat: x")), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(cli): exit code on error",
        "docs(readme): document flags",
        "feat: add json output",
        "feat(api)!: remove v1 endpoints",
        "fix: handle empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --quiet",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _parse_all(*self.MESSAGES))
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1 endpoints\n"
            "- handle empty file\n"
            "  - empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --quiet\n"
            "- add json output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs(readme):** document flags\n"
            "- Update README\n"
        )
        self.assertEqual(notes, expected)

    def test_output_is_independent_of_commit_order(self) -> None:
        forward = render_release_notes("2.0.0", _parse_all(*self.MESSAGES))
        backward = render_release_notes("2.0.0", _parse_all(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## 1.0.0\n\n_No notable changes._\n",
        )


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        version, notes = build_release("0.4.0", ["feat(core): add cache", "Tidy up"])
        self.assertEqual(version, "0.4.1")
        self.assertEqual(
            notes,
            "## 0.4.1\n\n### Features\n\n- **core:** add cache\n\n"
            "### Other Changes\n\n- Tidy up\n",
        )


if __name__ == "__main__":
    unittest.main()
