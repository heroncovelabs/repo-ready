import unittest

from repo_ready.changelog_builder_d25o6b_132 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_description=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --json flag\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config keys are now\n"
            "case sensitive\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config keys are now case sensitive")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nmentions BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            "feat:   ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_blank_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: break"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["feat: add", "fix: bug"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: bug", "docs: typo"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: tweak\n\nBREAKING CHANGE: output changed"]
        self.assertEqual(next_version("v1.2.3", commits), "2.0.0")

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: deps", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, ["fix: x"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "Update README",
        "fix(parser): handle tabs",
        "feat: add export",
        "chore(deps): bump lib",
        "feat(cli)!: remove --old flag",
        "fix: crash on empty file",
        "refactor: tidy\n\nBREAKING CHANGE: helpers moved to utils",
        "feat(api): add pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- helpers moved to utils\n"
            "- **cli:** remove --old flag\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** bump lib\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: bug"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- bug\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
