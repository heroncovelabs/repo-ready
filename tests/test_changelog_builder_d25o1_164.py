import unittest

from repo_ready.changelog_builder_d25o1_164 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): add button").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Rewrites loading.\n\n"
            "BREAKING CHANGE: config files must now be YAML\n"
            "and live in the project root.\n"
            "Refs: #12"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must now be YAML and live in the project root.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_breaking_footer_in_subject_line_is_not_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat():  empty scope",
            "feat: ",
            "Merge branch 'main' into dev",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Big rewrite\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Update README"]), "1.2.3")
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "chore: b"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["docs: a\n\nBREAKING CHANGE: docs site moved"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")
        self.assertEqual(next_version("0.4.2", ["chore: a"]), "0.4.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "feat(api)!: remove legacy endpoint",
        "fix: crash\n\nBREAKING CHANGE: config key renamed",
        "docs(guide): add tutorial",
    ]

    def test_grouped_output(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- config key renamed\n"
            "- **api:** remove legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** remove legacy endpoint\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: bump deps\n"
            "- docs(guide): add tutorial\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_output_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
