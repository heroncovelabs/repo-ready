import unittest

from repo_ready.changelog_builder_m23_c02 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add login")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT(api): x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(api): new auth flow\n"
            "\n"
            "Rework token handling.\n"
            "\n"
            "BREAKING CHANGE: tokens are now\n"
            "scoped per project\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "tokens are now scoped per project")
        self.assertIn("Rework token handling.", commit.body)

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: config renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config renamed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        self.assertFalse(parse_commit("Tweak\n\nBREAKING CHANGE: x").breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class NextVersionTests(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        commits = _commits("fix: a", "feat: b", "chore!: c")
        self.assertEqual(bump_level(commits, "1.4.2"), "major")
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = _commits("fix: a\n\nBREAKING CHANGE: removed flag")
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", _commits("fix: a", "feat(ui): b")), "1.5.0")

    def test_fix_and_perf_bump_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", _commits("fix: a")), "1.4.3")
        self.assertEqual(next_version("1.4.2", _commits("perf: a")), "1.4.3")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        commits = _commits("docs: a", "chore(ci): b", "Random message")
        self.assertIsNone(bump_level(commits, "1.4.2"))
        self.assertEqual(next_version("v1.4.2", commits), "1.4.2")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        commits = _commits("feat!: redesign", "fix: a")
        self.assertEqual(bump_level(commits, "0.3.7"), "minor")
        self.assertEqual(next_version("0.3.7", commits), "0.4.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commits = _commits("fix: a\n\nBREAKING CHANGE: b")
        self.assertEqual(next_version("0.3.7", commits), "0.4.0")

    def test_zero_x_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.7", _commits("feat: a")), "0.4.0")
        self.assertEqual(next_version("0.3.7", _commits("fix: a")), "0.3.8")
        self.assertEqual(next_version("0.0.1", _commits("fix: a")), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = [
        "fix(parser): handle empty input",
        "Update README",
        "feat: add export",
        "docs(readme): clarify install",
        "feat(api)!: remove v1 endpoints",
        "fix: correct typo\n\nBREAKING CHANGE: config key renamed",
        "feat(cli): add --json flag",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** remove v1 endpoints\n"
        "- config key renamed\n"
        "\n"
        "### Features\n"
        "\n"
        "- **cli:** add --json flag\n"
        "- add export\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **parser:** handle empty input\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- **docs(readme):** clarify install\n"
        "- Update README\n"
    )

    def test_grouped_markdown(self) -> None:
        version, notes = build_release("1.4.2", self.MESSAGES, date="2026-01-02")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_independent_of_commit_order(self) -> None:
        _, reversed_notes = build_release(
            "1.4.2", list(reversed(self.MESSAGES)), date="2026-01-02"
        )
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _commits("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
