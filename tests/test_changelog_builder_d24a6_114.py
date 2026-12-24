import unittest

from repo_ready.changelog_builder_d24a6_114 import (
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "refactor: rename config keys\n"
            "\n"
            "Body text explaining the change.\n"
            "\n"
            "BREAKING CHANGE: `timeout` is now `timeout_s`\n"
            "and is measured in seconds.\n"
            "Reviewed-by: Alice\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "`timeout` is now `timeout_s` and is measured in seconds.",
        )
        self.assertIn("Body text", commit.body)

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_footer_must_follow_blank_line(self) -> None:
        commit = parse_commit("fix: x\nBREAKING CHANGE: y")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Merge branch 'main' into dev")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)
        self.assertFalse(parse_commit("feat(): empty scope").conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: c"]), "2.0.0")
        self.assertEqual(
            next_version("v1.2.3", ["docs: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")
        self.assertIsNone(bump_level(["chore: a", "random message"]))

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: x"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: y\n\nBREAKING CHANGE: z"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: x"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "abc"):
            with self.assertRaises(ValueError):
                next_version(bad, ["fix: x"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "refactor(config)!: rename keys",
        "fix: crash\n\nBREAKING CHANGE: removes legacy mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, date="2026-12-24")
        expected = (
            "## 1.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- removes legacy mode\n"
            "- **config:** rename keys\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_ties_on_scope_and_subject_are_deterministic(self) -> None:
        commits = ["fix: x\n\nBREAKING CHANGE: b", "fix: x\n\nBREAKING CHANGE: a"]
        forward = render_release_notes("2.0.0", commits)
        backward = render_release_notes("2.0.0", list(reversed(commits)))
        self.assertEqual(forward, backward)
        self.assertIn("- a\n- b\n", forward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_accepts_parsed_commits(self) -> None:
        notes = render_release_notes("0.2.0", [parse_commit("feat(ui): dark mode")])
        self.assertIn("- **ui:** dark mode", notes)


if __name__ == "__main__":
    unittest.main()
