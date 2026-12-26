import unittest

from repo_ready.changelog_builder_d26o8a_171 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit("fix", None, "handle empty input", False, None, True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n\n"
            "Body text.\n\n"
            "BREAKING CHANGE: config keys are\n"
            "now snake_case\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now snake_case")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removes flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removes flag")

    def test_footer_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class NextVersionTest(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["feat: b", "fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1"),
            (["feat: b"], "0.4.1"),
            (["feat!: b"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.0", commits), expected)

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "Merge branch main"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])  # type: ignore[arg-type]


class RenderReleaseNotesTest(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat: add json output",
        "feat(api)!: rename endpoints",
        "fix: typo\n\nBREAKING CHANGE: removes --old flag",
        "feat(cli): add --quiet",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- typo (removes --old flag)\n"
            "\n"
            "### Features\n"
            "\n"
            "- add json output\n"
            "- **cli:** add --quiet\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs(readme):** clarify install\n"
            "- Merge pull request #7\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic(self) -> None:
        first = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(first, render_release_notes("2.0.0", list(self.COMMITS)))

    def test_empty_sections_skipped(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a", ""]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )


if __name__ == "__main__":
    unittest.main()
