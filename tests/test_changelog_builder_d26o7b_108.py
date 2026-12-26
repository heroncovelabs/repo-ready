import unittest

from repo_ready.changelog_builder_d26o7b_108 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(parser): add footer support")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "add footer support")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        commit = parse_commit("FIX: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")

    def test_body_is_separated_from_footers(self) -> None:
        commit = parse_commit("fix: a\n\nfirst paragraph\n\nReviewed-by: Z")
        self.assertEqual(commit.body, "first paragraph")
        self.assertEqual(commit.footers, (("Reviewed-by", "Z"),))

    def test_breaking_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(api)!: rename client")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer_is_detected_with_description(self) -> None:
        commit = parse_commit(
            "feat: new loader\n\nBREAKING CHANGE: the old loader is removed\n"
            "  use load() instead"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the old loader is removed use load() instead"
        )

    def test_breaking_change_footer_hyphenated_form(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: config keys renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config keys renamed")

    def test_breaking_change_footer_hash_separator(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE #42 dropped")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "42 dropped")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE is discussed here")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message_is_not_parsed_as_type(self) -> None:
        commit = parse_commit("Update the README\n\nSome details.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertEqual(commit.body, "Some details.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message_with_breaking_footer_is_breaking(self) -> None:
        commit = parse_commit("Drop python 3.8\n\nBREAKING CHANGE: 3.8 unsupported")
        self.assertFalse(commit.conventional)
        self.assertTrue(commit.breaking)

    def test_empty_scope_and_missing_subject_are_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)
        self.assertFalse(parse_commit("feat:").conventional)

    def test_crlf_line_endings_are_normalized(self) -> None:
        commit = parse_commit("fix(core): a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "b")


class TestVersions(unittest.TestCase):
    def test_parse_version_accepts_v_prefix(self) -> None:
        self.assertEqual(str(parse_version("v1.2.3")), "1.2.3")

    def test_parse_version_rejects_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_patch_bump_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: x")]), "1.2.4")

    def test_minor_bump_for_feature_resets_patch(self) -> None:
        commits = [parse_commit("fix: x"), parse_commit("feat: y")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_major_bump_for_breaking_resets_minor_and_patch(self) -> None:
        commits = [parse_commit("feat: y"), parse_commit("refactor!: z")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_major_bump_for_breaking_footer_on_fix(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE: gone")
        self.assertEqual(next_version("1.2.3", [commit]), "2.0.0")

    def test_no_releasable_commits_keeps_base_version(self) -> None:
        commits = [parse_commit("docs: readme"), parse_commit("Plain message")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_zero_x_breaking_change_bumps_minor(self) -> None:
        commit = parse_commit("feat!: drop old api")
        self.assertEqual(next_version("0.2.3", [commit]), "0.3.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE: gone")
        self.assertEqual(next_version("0.2.3", [commit]), "0.3.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", [parse_commit("feat: a")]), "0.2.4")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", [parse_commit("fix: a")]), "0.2.4")

    def test_zero_x_breaking_outranks_feature(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("0.2.3", commits), "0.3.0")

    def test_zero_x_bump_level_is_not_major(self) -> None:
        self.assertEqual(bump_level([parse_commit("feat!: b")], base_major=0), "minor")
        self.assertEqual(bump_level([parse_commit("feat!: b")], base_major=1), "major")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("Add stuff"), parse_commit("Fix things")]
        self.assertEqual(next_version("0.2.3", commits), "0.2.3")
        self.assertIsNone(bump_level(commits))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            parse_commit("chore: tidy"),
            parse_commit("fix: bug"),
            parse_commit("feat: thing"),
            parse_commit("feat!: removed"),
        ]
        notes = render_release_notes("2.0.0", commits)
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Bug Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))

    def test_breaking_footer_description_is_used_and_not_repeated(self) -> None:
        commit = parse_commit("feat(api): new client\n\nBREAKING CHANGE: v1 removed")
        notes = render_release_notes("2.0.0", [commit])
        self.assertIn("### Breaking Changes\n\n- **api:** v1 removed\n", notes)
        self.assertNotIn("new client", notes)
        self.assertEqual(notes.count("v1 removed"), 1)

    def test_scoped_entries_render_bold_scope(self) -> None:
        notes = render_release_notes("0.3.0", [parse_commit("fix(parser): trim")])
        self.assertIn("- **parser:** trim", notes)

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        notes = render_release_notes("0.2.4", [parse_commit("Tidy up the docs")])
        self.assertIn("### Other Changes\n\n- Tidy up the docs\n", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Bug Fixes", notes)

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        commits = [parse_commit("fix: b"), parse_commit("fix(a): c"), parse_commit("fix: a")]
        forward = render_release_notes("1.0.1", commits, date="2024-01-02")
        backward = render_release_notes("1.0.1", list(reversed(commits)), date="2024-01-02")
        self.assertEqual(forward, backward)
        self.assertTrue(forward.startswith("## [1.0.1] - 2024-01-02\n"))

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.0", [parse_commit("feat: only")])
        self.assertIn("### Features", notes)
        self.assertNotIn("### Breaking Changes", notes)
        self.assertNotIn("### Other Changes", notes)
        self.assertTrue(notes.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
