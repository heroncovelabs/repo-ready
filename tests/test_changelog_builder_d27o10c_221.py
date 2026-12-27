import unittest

from repo_ready.changelog_builder_d27o10c_221 import (
    build_changelog,
    bump_level,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ())
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "feat: new auth\n\nBody text.\n\nBREAKING CHANGE: tokens are now opaque"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("tokens are now opaque",))
        self.assertEqual(c.body, "Body text.")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: rename\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_descriptions, ("config key renamed",))

    def test_breaking_footer_continuation_lines_are_kept(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_descriptions, ("first line\nsecond line",))

    def test_breaking_footer_must_start_a_paragraph(self) -> None:
        c = parse_commit("feat: x\nsome text BREAKING CHANGE: not a footer")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_descriptions, ())

    def test_breaking_text_in_body_paragraph_is_not_a_footer(self) -> None:
        c = parse_commit("feat: x\n\nThis mentions BREAKING CHANGE: in prose.")
        self.assertFalse(c.breaking)

    def test_other_footers_are_recorded_but_not_breaking(self) -> None:
        c = parse_commit("fix: y\n\nReviewed-by: Ann\nRefs #12")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Ann"), ("Refs", "12")))

    def test_non_conventional_message_is_kept_as_other(self) -> None:
        c = parse_commit("Update the readme\n\nlonger details")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_non_conventional_with_bad_scope_is_not_parsed(self) -> None:
        self.assertFalse(parse_commit("fix(): empty scope").conventional)
        self.assertFalse(parse_commit("fix:nospace").conventional)

    def test_blank_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n")

    def test_crlf_messages_are_normalized(self) -> None:
        c = parse_commit("feat(ui): Button\r\n\r\nBREAKING CHANGE: colors\r\n")
        self.assertEqual(c.subject, "Button")
        self.assertEqual(c.breaking_descriptions, ("colors",))

    def test_parse_commits_preserves_order(self) -> None:
        parsed = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in parsed], ["fix", "feat"])


class TestNextVersionStable(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets_lower(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_non_releasing_types_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: deps", "docs: x"]), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Random message"]), "1.2.3")
        self.assertIsNone(bump_level("1.2.3", ["Random message"]))

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ["1.2", "1.2.3-rc1", "a.b.c", ""]:
            with self.subTest(base=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_accepts_already_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", parse_commits(["feat: a"])), "1.1.0")


class TestNextVersionPreOneZero(unittest.TestCase):
    def test_breaking_bumps_minor_while_major_is_zero(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop api"]), "0.5.0")

    def test_breaking_footer_bumps_minor_while_major_is_zero(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_feat_bumps_minor_while_major_is_zero(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")

    def test_fix_bumps_patch_while_major_is_zero(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_breaking_and_fix_together_bump_minor_only(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a", "feat!: b"]), "0.5.0")

    def test_bump_level_reports_minor_for_breaking_at_zero(self) -> None:
        self.assertEqual(bump_level("0.9.0", ["refactor!: x"]), "minor")

    def test_bump_level_reports_major_for_breaking_at_one(self) -> None:
        self.assertEqual(bump_level("1.0.0", ["refactor!: x"]), "major")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug one",
            "feat: feature one",
            "Plain message",
            "feat!: removed thing",
        ]
        notes = render_release_notes("2.0.0", commits)
        order = [
            "### BREAKING CHANGES",
            "### Features",
            "### Bug Fixes",
            "### Other Changes",
        ]
        positions = [notes.index(h) for h in order]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("- removed thing", notes)
        self.assertIn("- feature one", notes)
        self.assertIn("- bug one", notes)
        self.assertIn("- tidy", notes)
        self.assertIn("- Plain message", notes)

    def test_each_commit_appears_once(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: only once"])
        self.assertEqual(notes.count("only once"), 1)
        self.assertNotIn("### Features", notes)

    def test_scope_is_rendered_in_bold(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(core): patch it"])
        self.assertIn("- **core:** patch it", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertNotIn("BREAKING", notes)
        self.assertNotIn("Features", notes)
        self.assertNotIn("Other Changes", notes)
        self.assertIn("### Bug Fixes", notes)

    def test_header_with_optional_date(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## [1.0.0]\n"))
        self.assertTrue(
            render_release_notes("1.0.0", ["fix: a"], date="2024-05-01").startswith(
                "## [1.0.0] - 2024-05-01\n"
            )
        )

    def test_output_is_deterministic_and_ends_with_newline(self) -> None:
        commits = ["feat: a", "fix: b", "other"]
        first = render_release_notes("1.1.0", commits)
        self.assertEqual(first, render_release_notes("1.1.0", commits))
        self.assertTrue(first.endswith("\n"))
        self.assertFalse(first.endswith("\n\n"))

    def test_breaking_entry_uses_subject_and_scope(self) -> None:
        notes = render_release_notes("1.0.0", ["feat(api)!: remove v1"])
        self.assertIn("### BREAKING CHANGES\n\n- **api:** remove v1", notes)


class TestBuildChangelog(unittest.TestCase):
    def test_combines_version_bump_and_notes_for_zero_x(self) -> None:
        result = build_changelog("0.3.1", ["feat!: new core", "fix: typo"], date="2024-01-02")
        self.assertEqual(result.previous_version, "0.3.1")
        self.assertEqual(result.version, "0.4.0")
        self.assertEqual(result.bump, "minor")
        self.assertTrue(result.notes.startswith("## [0.4.0] - 2024-01-02\n"))
        self.assertIn("### BREAKING CHANGES", result.notes)

    def test_no_release_worthy_commits(self) -> None:
        result = build_changelog("2.0.0", ["Misc"])
        self.assertIsNone(result.bump)
        self.assertEqual(result.version, "2.0.0")


if __name__ == "__main__":
    unittest.main()
