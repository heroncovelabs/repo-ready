import unittest

from repo_ready.changelog_builder_d25o2_120 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key\n"
            "is now required\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now required"
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: env var renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "env var renamed")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            ": no type",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        commit = parse_commit("Update README\n\nbody")
        self.assertEqual(commit.subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def bump(self, base: str, *messages: str) -> str:
        return next_version(base, [parse_commit(m) for m in messages])

    def test_stable_bumps(self) -> None:
        self.assertEqual(self.bump("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(self.bump("1.2.3", "fix: a", "feat: b"), "1.3.0")
        self.assertEqual(self.bump("1.2.3", "feat: b", "chore!: c"), "2.0.0")
        self.assertEqual(
            self.bump("1.2.3", "docs: d\n\nBREAKING CHANGE: gone"), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(self.bump("0.4.1", "fix: a"), "0.4.2")
        self.assertEqual(self.bump("0.4.1", "feat: b"), "0.4.2")
        self.assertEqual(self.bump("0.4.1", "feat!: b"), "0.5.0")
        self.assertEqual(
            self.bump("0.4.1", "fix: a\n\nBREAKING CHANGE: removed"), "0.5.0"
        )

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(self.bump("1.2.3", "docs: a", "Merge branch"), "1.2.3")
        self.assertEqual(self.bump("0.1.0"), "0.1.0")

    def test_v_prefix_is_accepted(self) -> None:
        self.assertEqual(self.bump("v1.0.0", "feat: a"), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat: add JSON output",
        "feat(api)!: remove legacy endpoint",
        "fix: typo in help",
        "feat(cli): add --quiet flag",
        "docs(readme): explain usage\n\nBREAKING CHANGE: config moved to TOML",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-12-25\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **docs(readme):** explain usage — config moved to TOML\n"
        "- **feat(api):** remove legacy endpoint\n"
        "\n"
        "### Features\n"
        "\n"
        "- **cli:** add --quiet flag\n"
        "- add JSON output\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "- typo in help\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- **chore:** bump deps\n"
        "- Merge pull request #7\n"
    )

    def test_grouped_markdown(self) -> None:
        version, notes = build_release("1.4.0", self.MESSAGES, date="2026-12-25")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_is_independent_of_commit_order(self) -> None:
        _, notes = build_release("1.4.0", reversed(self.MESSAGES), "2026-12-25")
        self.assertEqual(notes, self.EXPECTED)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
