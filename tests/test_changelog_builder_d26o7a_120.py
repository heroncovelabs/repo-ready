import unittest

from repo_ready.changelog_builder_d26o7a_120 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_parses_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export button")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export button")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Fix: handle empty input").type, "fix")

    def test_parses_scope(self) -> None:
        commit = parse_commit("fix(parser): trim whitespace")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.description, "trim whitespace")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("docs(): typo").scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_parses_body_and_footers(self) -> None:
        message = (
            "fix: correct rounding\n\n"
            "Longer explanation line one\nline two.\n\n"
            "Reviewed-by: Ana\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertEqual(commit.body, "Longer explanation line one\nline two.")
        self.assertEqual(
            commit.footers, (("Reviewed-by", "Ana"), ("Refs", "#12"))
        )
        self.assertFalse(commit.breaking)

    def test_crlf_messages_parse_like_lf(self) -> None:
        commit = parse_commit("feat(x): y\r\n\r\nBody\r\n")
        self.assertEqual((commit.type, commit.scope, commit.description), ("feat", "x", "y"))
        self.assertEqual(commit.body, "Body")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_description_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_breaking_change_footer_marks_breaking(self) -> None:
        message = "feat: new auth\n\nBREAKING CHANGE: tokens are now opaque"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "tokens are now opaque")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        message = "refactor(core): rename module\n\nBREAKING-CHANGE: import path moved"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "import path moved")

    def test_breaking_footer_continuation_lines_are_joined(self) -> None:
        message = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        commit = parse_commit(message)
        self.assertEqual(commit.breaking_description, "first line\nsecond line")

    def test_breaking_footer_is_not_a_body_line(self) -> None:
        commit = parse_commit("feat: x\n\nSome prose.\n\nBREAKING CHANGE: gone")
        self.assertEqual(commit.body, "Some prose.")

    def test_footer_like_paragraph_before_prose_is_not_a_footer(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING CHANGE: not final\n\nTrailing prose.")
        self.assertFalse(commit.breaking)
        self.assertIn("BREAKING CHANGE: not final", commit.body)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev\n\nDetails here")
        self.assertIsInstance(commit, ConventionalCommit)
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "Merge branch 'main' into dev")
        self.assertEqual(commit.body, "Details here")
        self.assertFalse(commit.breaking)

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        commit = parse_commit("Rewrite everything\n\nBREAKING CHANGE: API removed")
        self.assertFalse(commit.conventional)
        self.assertTrue(commit.breaking)

    def test_empty_message_is_non_conventional(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.description, "")


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_non_semver(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "x.y.z"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_minor_for_feature_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_for_breaking_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(api)!: x", "feat: y"]), "2.0.0")

    def test_major_for_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: x\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_non_releasable_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "Random message"]), "1.2.3")

    def test_no_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update stuff"]), "1.2.3")

    def test_v_prefix_base_is_normalised(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove legacy"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: changed"]), "0.5.0"
        )

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new thing"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")

    def test_zero_x_breaking_wins_over_feature(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat!: b"]), "0.5.0")

    def test_zero_x_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("0.0.0", ["chore: tidy"]), "0.0.0")

    def test_one_point_zero_is_not_pre_one(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("0.1.0", [parse_commit("feat!: x")]), "0.2.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_fixed_order(self) -> None:
        notes = render_release_notes(
            "2.0.0",
            [
                "chore: bump deps",
                "fix: first fix",
                "feat: a feature",
                "feat!: breaking feature",
                "Plain message",
            ],
        )
        self.assertEqual(
            notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- breaking feature\n\n"
            "### Features\n\n"
            "- a feature\n\n"
            "### Fixes\n\n"
            "- first fix\n\n"
            "### Other Changes\n\n"
            "- bump deps\n"
            "- Plain message\n",
        )

    def test_breaking_commit_only_listed_under_breaking(self) -> None:
        notes = render_release_notes("1.0.0", ["fix: x\n\nBREAKING CHANGE: y"])
        self.assertIn("### Breaking Changes", notes)
        self.assertNotIn("### Fixes", notes)

    def test_scope_is_bolded(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(ui): new button"])
        self.assertIn("- **ui**: new button", notes)

    def test_non_conventional_commit_goes_to_other_changes(self) -> None:
        notes = render_release_notes("1.0.1", ["Quick hotfix on prod"])
        self.assertEqual(notes, "## 1.0.1\n\n### Other Changes\n\n- Quick hotfix on prod\n")

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only fix"])
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Features", notes)
        self.assertNotIn("Other", notes)

    def test_within_section_keeps_input_order(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: b", "fix: a"])
        self.assertLess(notes.index("- b"), notes.index("- a"))

    def test_rendering_is_deterministic(self) -> None:
        commits = ["feat: a", "fix(x): b", "docs: c"]
        self.assertEqual(
            render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits)
        )


if __name__ == "__main__":
    unittest.main()
