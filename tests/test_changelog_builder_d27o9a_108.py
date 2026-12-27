import unittest

from repo_ready.changelog_builder_d27o9a_108 import (
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export button")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export button")
        self.assertFalse(commit.breaking)
        self.assertFalse(commit.bang)
        self.assertIsNone(commit.breaking_description)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash on start").type, "fix")

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit_keeps_scope_with_dashes_and_slashes(self) -> None:
        commit = parse_commit("chore(ci/build-tools): bump action")
        self.assertEqual(commit.scope, "ci/build-tools")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.bang)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer_is_breaking(self) -> None:
        message = (
            "feat(config): switch to TOML\n"
            "\n"
            "Explains the reason.\n"
            "\n"
            "BREAKING CHANGE: config.json is no longer read"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertFalse(commit.bang)
        self.assertEqual(commit.breaking_description, "config.json is no longer read")
        self.assertEqual(commit.body, "Explains the reason.")
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "config.json is no longer read"),))

    def test_breaking_hyphen_footer_is_breaking(self) -> None:
        commit = parse_commit("fix: tighten validation\n\nBREAKING-CHANGE: empty names rejected")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "empty names rejected")

    def test_multiline_breaking_footer_continues(self) -> None:
        message = (
            "refactor: rename module\n"
            "\n"
            "BREAKING CHANGE: the old module\n"
            "is removed entirely"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "the old module\nis removed entirely")

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        commit = parse_commit("feat: thing\n\nbreaking change: maybe")
        self.assertFalse(commit.breaking)

    def test_non_footer_tokens_are_not_breaking(self) -> None:
        commit = parse_commit("fix: thing\n\nReviewed-by: Someone\nRefs: #12")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, (("Reviewed-by", "Someone"), ("Refs", "#12")))

    def test_crlf_message_is_normalized(self) -> None:
        commit = parse_commit("fix(core): edge\r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(commit.scope, "core")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "gone")

    def test_non_conventional_message_is_not_raised(self) -> None:
        commit = parse_commit("Update the readme\n\nMore detail here.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)

    def test_non_conventional_empty_scope_is_rejected(self) -> None:
        self.assertFalse(parse_commit("fix(): nothing").conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_message_is_not_conventional(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")

    def test_non_conventional_breaking_footer_is_ignored_for_bump(self) -> None:
        self.assertIsNone(bump_level(["Merge branch 'x'\n\nBREAKING CHANGE: nope"]))


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major_after_1_0(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: remove legacy"]), "2.0.0")

    def test_breaking_footer_bumps_major_after_1_0(self) -> None:
        self.assertEqual(
            next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"]),
            "2.0.0",
        )

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat(ui): dark mode"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: crash"]), "1.4.3")

    def test_highest_bump_wins(self) -> None:
        commits = ["fix: a", "feat: b", "fix: c", "feat!: d"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat: b"]), "1.5.0")

    def test_other_types_do_not_release(self) -> None:
        commits = ["docs: readme", "chore(deps): bump", "Plain message"]
        self.assertIsNone(bump_level(commits, "1.4.2"))
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")

    def test_empty_commit_list_returns_base(self) -> None:
        self.assertEqual(next_version("3.0.1", []), "3.0.1")

    def test_v_prefix_on_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_invalid_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])
        with self.assertRaises(ValueError):
            next_version("1.2.3-rc1", ["fix: x"])

    def test_accepts_raw_messages_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")
        self.assertEqual(next_version("1.0.0", ["feat: x"]), "1.1.0")


class TestPreOneZeroRules(unittest.TestCase):
    def test_breaking_bumps_minor_for_0_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: new config"]), "0.5.0")

    def test_breaking_footer_bumps_minor_for_0_x(self) -> None:
        self.assertEqual(
            next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: gone"]),
            "0.5.0",
        )

    def test_feat_bumps_minor_for_0_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: thing"]), "0.5.0")

    def test_fix_bumps_patch_for_0_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: thing"]), "0.4.8")

    def test_breaking_and_fix_bump_minor_not_major_for_0_x(self) -> None:
        self.assertEqual(next_version("0.0.9", ["fix: a", "fix!: b"]), "0.1.0")

    def test_breaking_bumps_major_once_past_0(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix!: b"]), "2.0.0")

    def test_bump_level_reports_minor_for_0_x_breaking(self) -> None:
        self.assertEqual(bump_level(["feat!: x"], "0.9.0"), "minor")
        self.assertEqual(bump_level(["feat!: x"], "1.9.0"), "major")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: a bug",
            "feat: a feature",
            "feat(api)!: breaking feature",
            "Not conventional",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** breaking feature\n"
            "\n"
            "### Features\n"
            "\n"
            "- a feature\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- a bug\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Not conventional\n"
            "- chore: tidy\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_lists_description(self) -> None:
        notes = render_release_notes("1.0.0", ["fix: x\n\nBREAKING CHANGE: y gone"])
        self.assertIn("### Breaking Changes\n\n- x\n  - BREAKING: y gone\n", notes)
        self.assertNotIn("Bug Fixes", notes)

    def test_breaking_commit_appears_once(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: once"])
        self.assertEqual(notes.count("once"), 1)
        self.assertNotIn("### Features", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- only\n")

    def test_output_is_independent_of_input_order(self) -> None:
        commits = ["fix(b): two", "feat: z", "fix(a): one", "feat(m): y"]
        forward = render_release_notes("1.1.0", commits)
        backward = render_release_notes("1.1.0", list(reversed(commits)))
        self.assertEqual(forward, backward)

    def test_no_date_omits_parenthesised_date(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: x"]).startswith("## 1.0.0\n"))

    def test_empty_release_has_only_heading(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")

    def test_scope_is_rendered_in_bold(self) -> None:
        self.assertIn("- **parser:** handle quotes", render_release_notes("1.0.0", ["fix(parser): handle quotes"]))


if __name__ == "__main__":
    unittest.main()
