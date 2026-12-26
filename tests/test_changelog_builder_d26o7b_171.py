import unittest

from repo_ready.changelog_builder_d26o7b_171 import (
    build_release,
    group_commits,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export command")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export command")
        self.assertFalse(commit.breaking)

    def test_body_is_separated_from_footers(self) -> None:
        message = "fix: handle empty input\n\nLonger explanation\nover two lines.\n\nRefs: #12"
        commit = parse_commit(message)
        self.assertEqual(commit.body, "Longer explanation\nover two lines.")
        self.assertEqual(commit.footers, (("Refs", "#12"),))
        self.assertFalse(commit.breaking)

    def test_exclamation_marker_is_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking_marker)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer_is_breaking(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\nBREAKING CHANGE: config.yaml keys were renamed"
        )
        self.assertTrue(commit.breaking_footer)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "config.yaml keys were renamed"),))

    def test_breaking_change_hyphen_footer_and_continuation_lines(self) -> None:
        commit = parse_commit(
            "fix: rework parser\n\nBREAKING-CHANGE: old flags\nno longer accepted\nRefs: #3"
        )
        self.assertTrue(commit.breaking_footer)
        self.assertEqual(
            commit.footers,
            (("BREAKING-CHANGE", "old flags\nno longer accepted"), ("Refs", "#3")),
        )

    def test_lowercase_breaking_change_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: wording only")
        self.assertFalse(commit.breaking_footer)
        self.assertFalse(commit.breaking)

    def test_footer_text_inside_body_paragraph_is_not_a_footer(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING CHANGE: mentioned here\n\nTrailing body paragraph.")
        self.assertFalse(commit.breaking_footer)
        self.assertEqual(commit.footers, ())

    def test_non_conventional_message_is_not_breaking(self) -> None:
        commit = parse_commit("Update the README\n\nBREAKING CHANGE: nothing really")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.description, "Update the README")
        self.assertFalse(commit.breaking)

    def test_scope_only_recognised_in_parentheses(self) -> None:
        commit = parse_commit("feat(parser): add scoped support")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.description, "add scoped support")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_description_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)


class NextVersionTests(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: typo"]), "1.2.4")

    def test_minor_for_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_for_breaking_footer_from_1_x(self) -> None:
        commits = ["feat: a", "fix: b\n\nBREAKING CHANGE: removed b"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_major_for_exclamation_marker_from_1_x(self) -> None:
        self.assertEqual(next_version("1.2.3", ["refactor!: rename"]), "2.0.0")

    def test_no_release_triggering_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "chore: deps", "nope"]), "1.2.3")

    def test_v_prefix_on_base_version_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_invalid_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])


class PreOneZeroVersionTests(unittest.TestCase):
    def test_feat_bumps_minor_below_1(self) -> None:
        self.assertEqual(next_version("0.3.4", ["feat: new"]), "0.4.0")

    def test_fix_bumps_patch_below_1(self) -> None:
        self.assertEqual(next_version("0.3.4", ["fix: bug"]), "0.3.5")

    def test_breaking_footer_bumps_minor_not_major_below_1(self) -> None:
        commit = "fix: rework\n\nBREAKING CHANGE: api moved"
        self.assertEqual(next_version("0.3.4", [commit]), "0.4.0")

    def test_breaking_marker_bumps_minor_not_major_below_1(self) -> None:
        self.assertEqual(next_version("0.3.4", ["feat!: drop thing"]), "0.4.0")

    def test_breaking_wins_over_feat_and_fix_below_1(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_zero_patch_fix_below_1(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: first"]), "0.0.1")


class GroupingAndRenderingTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: bump deps",
            "fix: crash on start",
            "feat: add search",
            "feat!: remove legacy mode",
            "Plain non conventional change",
            "docs: clarify usage",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        self.assertEqual(
            notes,
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove legacy mode\n"
            "\n"
            "### Features\n"
            "\n"
            "- add search\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
            "- Plain non conventional change\n"
            "- clarify usage\n",
        )

    def test_scoped_entries_render_scope_prefix(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(cli): add flag", "fix: plain"])
        self.assertIn("- **cli:** add flag", notes)
        self.assertIn("- plain", notes)
        self.assertNotIn("**plain", notes)

    def test_non_conventional_commit_goes_to_other_changes(self) -> None:
        groups = group_commits(["Initial import"])
        self.assertEqual([c.description for c in groups["Other Changes"]], ["Initial import"])
        self.assertEqual(groups["Breaking Changes"], [])

    def test_breaking_commit_listed_once_under_breaking(self) -> None:
        groups = group_commits(["fix: x\n\nBREAKING CHANGE: y"])
        self.assertEqual(len(groups["Breaking Changes"]), 1)
        self.assertEqual(groups["Fixes"], [])

    def test_empty_sections_are_omitted_and_date_optional(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: only fix"])
        self.assertEqual(notes, "## [0.1.1]\n\n### Fixes\n\n- only fix\n")

    def test_rendering_is_deterministic_for_same_input(self) -> None:
        commits = ["feat: a", "fix: b", "chore: c"]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits))

    def test_build_release_combines_version_bump_and_notes(self) -> None:
        release = build_release("0.5.0", ["feat!: new api"], date="2026-03-04")
        self.assertEqual(release.base_version, "0.5.0")
        self.assertEqual(release.version, "0.6.0")
        self.assertEqual(release.bump, "minor")
        self.assertTrue(release.notes.startswith("## [0.6.0] - 2026-03-04\n"))
        self.assertIn("### Breaking Changes", release.notes)


if __name__ == "__main__":
    unittest.main()
