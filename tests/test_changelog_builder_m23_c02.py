import unittest

from repo_ready.changelog_builder_m23_c02 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            Commit(subject="handle empty input", type="fix", conventional=True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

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
            "Body explaining the change.\n"
            "\n"
            "BREAKING CHANGE: the `env` key is now\n"
            "  called `environment`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `env` key is now called `environment`."
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed y")

    def test_breaking_footer_must_start_line(self) -> None:
        commit = parse_commit("fix: x\n\nThis mentions BREAKING CHANGE: inline.")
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
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "fix(x)!: c"], "2.0.0"),
            (["chore: c\n\nBREAKING CHANGE: drop py3.8"], "2.0.0"),
            (["docs: a", "Update README"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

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
                self.assertEqual(next_version("0.4.1", _parse_all(*messages)), expected)

    def test_pre_1_0_breaking_never_reaches_1_0(self) -> None:
        self.assertEqual(next_version("0.0.3", _parse_all("feat!: x")), "0.1.0")

    def test_v_prefix_is_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.0", _parse_all("fix: a")), "2.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_sections_in_order(self) -> None:
        commits = _parse_all(
            "docs: update guide",
            "fix(cli): exit code on error",
            "feat(api): add pagination",
            "Tidy things up",
            "feat!: remove legacy mode",
            "refactor(core): x\n\nBREAKING CHANGE: Core.run is now async",
            "feat: add export",
        )
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove legacy mode\n"
            "- **core:** Core.run is now async\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tidy things up\n"
            "- **docs:** update guide\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_output_is_independent_of_input_order(self) -> None:
        commits = _parse_all("fix(b): two", "fix(a): one", "feat: x", "chore(ci): y")
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(reversed(commits))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
