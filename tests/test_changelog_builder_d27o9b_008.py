import unittest

from repo_ready.changelog_builder_d27o9b_008 import (
    BUMP_MAJOR,
    BUMP_MINOR,
    BUMP_NONE,
    BUMP_PATCH,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(parser): add footer support")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add footer support")
        self.assertFalse(c.breaking)

    def test_type_without_scope(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer_sets_breaking_and_description(self) -> None:
        msg = "feat: new config\n\nSome body text.\n\nBREAKING CHANGE: config file moved to TOML"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config file moved to TOML")
        self.assertEqual(c.body, "Some body text.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config file moved to TOML"),))

    def test_breaking_change_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "y")

    def test_multiline_breaking_footer_continuation(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_lowercase_breaking_change_is_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: not a footer token")
        self.assertFalse(c.breaking)

    def test_other_footers_are_kept_but_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nReviewed-by: Ann\nRefs #12")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Ann"), ("Refs", "12")))

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the README\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the README")
        self.assertFalse(c.breaking)

    def test_non_conventional_with_breaking_text_is_not_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): x").conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:x").conventional)

    def test_crlf_line_endings(self) -> None:
        c = parse_commit("fix(core): y\r\n\r\nBREAKING CHANGE: z\r\n")
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.breaking_description, "z")


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_from_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_from_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_major_from_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore(api)!: drop"]), "2.0.0")

    def test_highest_bump_wins(self) -> None:
        commits = ["fix: a", "feat: b", "feat(x)!: c", "fix: d"]
        self.assertEqual(next_version("3.4.5", commits), "4.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "Random commit"]), "1.2.3")

    def test_empty_commit_list(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefixed_base(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_scoped_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(ui): button"]), "2.1.0")

    def test_scoped_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("2.0.0", ["fix(ui): button"]), "2.0.1")

    def test_non_conventional_does_not_bump(self) -> None:
        self.assertEqual(next_version("2.0.0", ["quick tweak"]), "2.0.0")

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove flag"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor_not_major(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_zero_x_feat_bumps_patch_not_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add thing"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: add thing"]), "0.4.3")

    def test_zero_x_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.2", ["ci: tweak"]), "0.4.2")

    def test_zero_x_breaking_with_feat_still_minor(self) -> None:
        self.assertEqual(
            next_version("0.9.9", ["feat: a", "feat!: b"]), "0.10.0"
        )

    def test_one_point_zero_breaking_is_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix!: b"]), "2.0.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug one",
            "feat: feature one",
            "feat(api)!: breaking feature\n\nBREAKING CHANGE: endpoint moved",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** breaking feature\n"
            "  - endpoint moved\n"
            "\n"
            "### Features\n"
            "\n"
            "- feature one\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_breaking_fix_appears_only_under_breaking(self) -> None:
        notes = render_release_notes("1.0.0", ["fix!: y"])
        self.assertIn("### Breaking Changes", notes)
        self.assertNotIn("### Bug Fixes", notes)

    def test_scoped_entries_render_bold_scope(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(core): patch it"])
        self.assertIn("- **core:** patch it", notes)

    def test_non_conventional_goes_to_other(self) -> None:
        notes = render_release_notes("1.0.1", ["Just a message"])
        self.assertEqual(notes, "## [1.0.1]\n\n### Other Changes\n\n- Just a message\n")

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only fix"])
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Features", notes)
        self.assertNotIn("Other", notes)

    def test_input_order_kept_within_group(self) -> None:
        notes = render_release_notes("1.1.0", ["feat: b", "feat: a"])
        self.assertLess(notes.index("- b"), notes.index("- a"))

    def test_deterministic(self) -> None:
        commits = ["feat: a", "fix(x): b", "misc"]
        self.assertEqual(
            render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits)
        )


class TestBuildRelease(unittest.TestCase):
    def test_build_release_combines_version_and_notes(self) -> None:
        r = build_release("0.4.2", ["feat(cli): new flag", "fix: crash"])
        self.assertEqual(r.base_version, "0.4.2")
        self.assertEqual(r.bump, BUMP_PATCH)
        self.assertEqual(r.version, "0.4.3")
        self.assertIn("## [0.4.3]", r.notes)

    def test_bump_kinds(self) -> None:
        self.assertEqual(build_release("1.0.0", ["feat!: x"]).bump, BUMP_MAJOR)
        self.assertEqual(build_release("1.0.0", ["feat: x"]).bump, BUMP_MINOR)
        self.assertEqual(build_release("1.0.0", ["docs: x"]).bump, BUMP_NONE)

    def test_zero_x_breaking_release_bump_is_minor_version(self) -> None:
        r = build_release("0.4.2", ["refactor!: x"])
        self.assertEqual(r.version, "0.5.0")
        self.assertEqual(r.bump, BUMP_MINOR)


if __name__ == "__main__":
    unittest.main()
