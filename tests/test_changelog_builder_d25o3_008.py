import unittest

from repo_ready.changelog_builder_d25o3_008 import (
    Commit,
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.is_conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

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
            "BREAKING CHANGE: the `paths` key is now required\n"
            "and must be a list.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now required and must be a list."
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_breaking_change_in_header_subject_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            ": no type",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.is_conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertEqual(commit.subject, "Update stuff")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: c", "fix: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: d"]), "2.0.0")

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: readme", "chore(deps): bump", "Random message"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertIsNone(determine_bump("1.2.3", commits))

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(determine_bump("0.4.2", ["feat(api)!: x"]), "minor")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["chore: y\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: x"]), "0.0.2")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: x"]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(parser): trim whitespace",
        "Merge pull request #7",
        "feat(cli): add --json",
        "feat!: drop python 3.10",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat: add config",
    ]

    def test_grouped_sections_in_order(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.10\n"
            "- empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json\n"
            "- add config\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** trim whitespace\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- chore: tidy\n",
        )

    def test_output_is_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.1", ["feat(ui): dark mode", "fix: typo"])
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(release.bump, "minor")
        self.assertTrue(release.notes.startswith("## 0.10.0\n"))
        self.assertIn("- **ui:** dark mode", release.notes)


if __name__ == "__main__":
    unittest.main()
