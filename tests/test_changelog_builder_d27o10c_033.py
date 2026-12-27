import unittest

from repo_ready.changelog_builder_d27o10c_033 import (
    build_release,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(parser): support footers")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support footers")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        commit = parse_commit("FIX: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")

    def test_body_and_footers_are_separated_from_subject(self) -> None:
        message = (
            "fix: keep order\n"
            "\n"
            "First paragraph of body.\n"
            "\n"
            "Reviewed-by: Ada\n"
            "Refs #42"
        )
        commit = parse_commit(message)
        self.assertEqual(commit.body, "First paragraph of body.")
        self.assertEqual(
            commit.footers, (("Reviewed-by", "Ada"), ("Refs", "42"))
        )
        self.assertFalse(commit.breaking)

    def test_breaking_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer_marks_breaking(self) -> None:
        commit = parse_commit(
            "feat: new config\n\nBREAKING CHANGE: config keys were renamed"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config keys were renamed",))

    def test_non_conventional_message_is_not_parsed(self) -> None:
        commit = parse_commit("Update the README\n\nmore words")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertFalse(commit.breaking)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:nothing").conventional)


class TestBreakingFooters(unittest.TestCase):
    def test_breaking_change_footer_with_hyphen_token(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("y changed",))

    def test_multiline_breaking_footer_keeps_continuation(self) -> None:
        commit = parse_commit(
            "feat: x\n\nBREAKING CHANGE: first line\n    second line"
        )
        self.assertEqual(commit.breaking_notes, ("first line\nsecond line",))

    def test_lowercase_breaking_change_is_not_a_breaking_footer(self) -> None:
        commit = parse_commit("feat: x\n\nBreaking change: maybe")
        self.assertFalse(commit.breaking)

    def test_breaking_footer_in_non_conventional_message_is_ignored(self) -> None:
        commit = parse_commit("misc edits\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_breaking_footer_bumps_major_on_stable_base(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_breaking_footer_is_rendered_in_breaking_section(self) -> None:
        notes = render_release_notes(
            "2.0.0", ["feat: x\n\nBREAKING CHANGE: y is gone"]
        )
        self.assertIn("### Breaking Changes", notes)
        self.assertIn("  - BREAKING CHANGE: y is gone", notes)
        self.assertNotIn("### Features", notes)


class TestScopedCommits(unittest.TestCase):
    def test_scope_is_rendered_in_bold_prefix(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(auth): add tokens"])
        self.assertIn("- **auth:** add tokens", notes)

    def test_scoped_fix_is_grouped_as_fix(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(db): close cursors"])
        self.assertIn("### Fixes\n\n- **db:** close cursors", notes)

    def test_scope_does_not_change_version_bump(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat(ui): button"]), "1.1.0")
        self.assertEqual(next_version("1.0.0", ["fix(ui): button"]), "1.0.1")


class TestNonConventionalCommits(unittest.TestCase):
    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["Initial commit", "wip stuff"]), "1.2.3"
        )

    def test_non_conventional_commits_land_in_other_changes(self) -> None:
        notes = render_release_notes("1.2.3", ["Merge branch 'main'"])
        self.assertIn("### Other Changes\n\n- Merge branch 'main'", notes)
        self.assertNotIn("### Breaking Changes", notes)

    def test_non_conventional_does_not_hide_real_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["misc", "feat: add"]), "1.3.0"
        )

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: a", "chore: b", "ci: c"]), "1.2.3"
        )


class TestZeroMajorBumps(unittest.TestCase):
    def test_breaking_change_bumps_minor_before_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove flag"]), "0.5.0")

    def test_breaking_footer_bumps_minor_before_1_0(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_feat_bumps_patch_before_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.4.3")

    def test_fix_bumps_patch_before_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: patch"]), "0.4.3")

    def test_highest_bump_wins_before_1_0(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: a", "feat: b", "feat!: c"]), "0.5.0"
        )

    def test_major_zero_never_jumps_to_1_0(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: huge"]), "0.10.0")

    def test_zero_major_release_notes_use_new_version(self) -> None:
        release = build_release("0.4.2", ["feat!: remove flag"], date="2026-02-01")
        self.assertEqual(release.version, "0.5.0")
        self.assertEqual(release.bump, "major")
        self.assertTrue(release.notes.startswith("## [0.5.0] - 2026-02-01\n"))


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["feat: x"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_no_releasable_commits_keep_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_parsed_commits_are_accepted(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: x")]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: a fix",
            "feat: a feature",
            "feat!: a breaking feature",
        ]
        notes = render_release_notes("2.0.0", commits)
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertIn("### Fixes", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Breaking Changes", notes)
        self.assertNotIn("### Other Changes", notes)

    def test_heading_includes_date_when_given(self) -> None:
        self.assertTrue(
            render_release_notes("1.0.0", ["fix: a"], date="2026-01-02").startswith(
                "## [1.0.0] - 2026-01-02\n"
            )
        )
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## [1.0.0]\n"))

    def test_output_is_deterministic(self) -> None:
        commits = ["feat(a): one", "fix: two", "random", "feat!: three"]
        first = render_release_notes("3.0.0", commits, date="2026-01-01")
        second = render_release_notes("3.0.0", list(commits), date="2026-01-01")
        self.assertEqual(first, second)

    def test_commit_order_is_preserved_within_section(self) -> None:
        notes = render_release_notes("1.1.0", ["feat: b", "feat: a"])
        self.assertLess(notes.index("- b"), notes.index("- a"))

    def test_rejects_non_string_commits(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", [42])


if __name__ == "__main__":
    unittest.main()
