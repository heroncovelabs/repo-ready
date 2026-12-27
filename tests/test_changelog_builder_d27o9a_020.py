import unittest

from repo_ready.changelog_builder_d27o9a_020 import (
    build_release_notes,
    next_version,
    parse_commit,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.category, "fix")

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("feat(api): add export endpoint")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add export endpoint")
        self.assertEqual(commit.category, "feature")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: Shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.category, "breaking")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "fix: correct parser\n\nBody text.\n\nBREAKING CHANGE: config keys renamed"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys renamed")
        self.assertEqual(commit.subject, "correct parser")
        self.assertEqual(commit.category, "breaking")

    def test_breaking_hyphen_footer(self) -> None:
        commit = parse_commit("chore: x\n\nBREAKING-CHANGE: moved file")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "moved file")

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertEqual(commit.body, "more detail")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.category, "other")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): nothing").conventional)

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_bump_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_bump_for_feature(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_major_bump_for_breaking_footer(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg, "feat: b"]), "2.0.0")

    def test_major_bump_for_bang(self) -> None:
        self.assertEqual(next_version("3.4.5", ["feat!: x"]), "4.0.0")

    def test_no_release_worthy_commits(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["chore: tidy", "docs: x"]))
        self.assertIsNone(next_version("1.2.3", ["Just a message"]))
        self.assertIsNone(next_version("1.2.3", []))

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: y"]), "0.3.0")

    def test_pre_1_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), "0.2.4")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_pre_1_non_release_commits(self) -> None:
        self.assertIsNone(next_version("0.2.3", ["docs: a", "nonconventional"]))

    def test_highest_level_wins(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c", "fix: d"]
        self.assertEqual(next_version("1.0.0", commits), "2.0.0")
        self.assertEqual(next_version("0.9.0", commits), "0.10.0")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(base=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_non_string_base_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_commits_as_bare_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", ""])


class TestBuildReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered_output(self) -> None:
        commits = [
            "fix: a",
            "feat(ui): b",
            "feat: c",
            "chore: d",
            "feat!: e",
        ]
        expected = (
            "## [1.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- e\n"
            "\n"
            "### Features\n"
            "\n"
            "- c\n"
            "- **ui:** b\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- a\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- d\n"
        )
        self.assertEqual(build_release_notes(commits, "v1.0.0"), expected)

    def test_breaking_footer_note_is_listed(self) -> None:
        notes = build_release_notes(["feat: x\n\nBREAKING CHANGE: drop"])
        self.assertEqual(
            notes,
            "## [Unreleased]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- x\n"
            "  - BREAKING CHANGE: drop\n",
        )

    def test_empty_input_renders_placeholder(self) -> None:
        self.assertEqual(
            build_release_notes([], "0.1.0"),
            "## [0.1.0]\n\n_No notable changes._\n",
        )

    def test_output_is_deterministic(self) -> None:
        commits = ["fix: b", "fix: a", "feat: c"]
        self.assertEqual(
            build_release_notes(commits, "1.0.0"),
            build_release_notes(list(reversed(commits)), "1.0.0"),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_release_notes(["fix: a"], "1.0")

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_release_notes(["  "], "1.0.0")


if __name__ == "__main__":
    unittest.main()
