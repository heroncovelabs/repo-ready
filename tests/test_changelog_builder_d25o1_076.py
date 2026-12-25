import unittest

from repo_ready.changelog_builder_d25o1_076 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config keys are now\n"
            "snake_case\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config keys are now snake_case"
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_footer_text_in_subject_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Merge branch")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "chore: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), "major")
        self.assertIsNone(bump_level(["docs: a", "Update README"]))
        self.assertIsNone(bump_level([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: a", "WIP"]), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix!: a"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat!: remove legacy mode",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now rejected",
        "feat: add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now rejected\n"
            "- remove legacy mode\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- remove legacy mode\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore(deps):** bump lib\n"
            "- Update README\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        notes = render_release_notes("1.0.0", [])
        self.assertEqual(notes, "## 1.0.0\n\nNo notable changes.\n")


if __name__ == "__main__":
    unittest.main()
