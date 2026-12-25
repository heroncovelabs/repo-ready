import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o1_152 import (
    BREAKING,
    FEATURES,
    FIXES,
    OTHER,
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(
            commit,
            Commit(
                type="feat",
                scope=None,
                subject="add login",
                breaking=False,
                breaking_note="",
                conventional=True,
            ),
        )
        self.assertEqual(commit.section, FEATURES)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertEqual(commit.section, FIXES)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): shiny").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.section, BREAKING)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nLonger body.\n\nBREAKING CHANGE: config.yml is no longer read\n"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config.yml is no longer read")
        self.assertEqual(commit.section, BREAKING)

    def test_breaking_change_hyphen_footer_with_continuation(self) -> None:
        message = "fix: rename flag\n\nBREAKING-CHANGE: --old is gone,\nuse --new instead\nRefs: #12"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "--old is gone, use --new instead")

    def test_breaking_text_in_body_prose_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_crlf_and_surrounding_whitespace(self) -> None:
        commit = parse_commit("\n  feat(core): thing  \r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(commit.subject, "thing")
        self.assertEqual(commit.breaking_note, "gone")

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "feat add thing", "feat:missing space", "fix(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.section, OTHER)

    def test_non_conventional_keeps_first_line_as_subject(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_other_conventional_types_are_other(self) -> None:
        self.assertEqual(parse_commit("docs: typo").section, OTHER)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("feat: x").type = "fix"


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["feat: b\n\nBREAKING CHANGE: d"], "2.0.0"),
            (["docs: a", "Merge branch x"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat!: b"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
            (["chore: a"], "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", _parse_all(*messages)), expected)

    def test_breaking_from_zero_zero(self) -> None:
        self.assertEqual(next_version("0.0.3", _parse_all("feat!: x")), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "", None):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        commits = _parse_all(
            "docs: update guide",
            "fix(cli): exit code",
            "feat(ui): dark mode",
            "Merge pull request #7",
            "feat: export csv",
            "feat(api)!: remove v1",
            "fix: crash\n\nBREAKING CHANGE: settings reset",
        )
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- settings reset\n"
            "- **api:** remove v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- export csv\n"
            "- **ui:** dark mode\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- update guide\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_output_independent_of_commit_order(self) -> None:
        commits = _parse_all("fix(b): two", "fix(a): one", "feat: x", "chore: y")
        self.assertEqual(
            render_release_notes("1.0.1", commits),
            render_release_notes("1.0.1", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _parse_all("fix: only"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- only\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")


if __name__ == "__main__":
    unittest.main()
