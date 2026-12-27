import unittest

from repo_ready.changelog_builder_d27o9b_144 import (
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

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `path` option was removed\n"
            "and replaced by `paths`.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the `path` option was removed and replaced by `paths`.",
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.subject, "Merge branch 'main'")
        self.assertFalse(commit.breaking)

    def test_missing_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("").conventional)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "chore: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), "major")
        self.assertIsNone(bump_level(["docs: a", "random message"]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: a"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: a\n\nBREAKING CHANGE: behaviour changed"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        footer = ["fix: a\n\nBREAKING CHANGE: b"]
        self.assertEqual(next_version("0.4.2", footer), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat: add export command",
        "fix: crash on empty file",
        "feat(api)!: remove legacy route",
        "refactor: tidy\n\nBREAKING CHANGE: `Loader` renamed to `Reader`",
        "feat(cli): colour output",
    ]

    def test_grouped_and_ordered_sections(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-27")
        expected = (
            "## 2.0.0 - 2026-12-27\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy route\n"
            "- `Loader` renamed to `Reader`\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** colour output\n"
            "- add export command\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **deps:** chore: bump lib\n"
            "- Update README\n"
        )
        self.assertEqual(notes, expected)

    def test_output_is_independent_of_commit_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_accepts_parsed_commits(self) -> None:
        notes = render_release_notes("0.2.0", [parse_commit("feat(ui): dark mode")])
        self.assertIn("- **ui:** dark mode", notes)


if __name__ == "__main__":
    unittest.main()
