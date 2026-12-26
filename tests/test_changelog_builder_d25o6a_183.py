import unittest

from repo_ready.changelog_builder_d25o6a_183 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty lockfile")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty lockfile")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_body_and_footers_are_separated_from_subject(self) -> None:
        msg = "feat: add thing\n\nLonger body line.\n\nRefs: #12\nReviewed-by: Ann"
        c = parse_commit(msg)
        self.assertEqual(c.subject, "add thing")
        self.assertEqual(c.body, "Longer body line.")
        self.assertEqual(
            [(f.token, f.value) for f in c.footers],
            [("Refs", "#12"), ("Reviewed-by", "Ann")],
        )
        self.assertFalse(c.breaking)

    def test_breaking_footer_marks_commit_breaking(self) -> None:
        c = parse_commit("feat: new api\n\nBREAKING CHANGE: old api removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("old api removed",))
        self.assertEqual(c.type, "feat")

    def test_breaking_change_hyphen_footer_marks_commit_breaking(self) -> None:
        c = parse_commit("fix: tighten parser\n\nBREAKING-CHANGE: strict mode default")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("strict mode default",))

    def test_multiline_breaking_footer_keeps_continuation_lines(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\ncontinued here"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_notes, ("first line\ncontinued here",))

    def test_breaking_change_outside_footer_is_not_a_footer(self) -> None:
        # Only a trailing footer paragraph counts; prose mentioning it does not.
        c = parse_commit("feat: x\n\nBREAKING CHANGE: mentioned in body\n\nPlain closing prose.")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ())
        self.assertEqual(c.type, "feat")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle CRLF")
        self.assertTrue(c.conventional)
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle CRLF")

    def test_scope_with_bang_is_breaking(self) -> None:
        c = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertEqual(c.scope, "api")
        self.assertTrue(c.breaking)

    def test_empty_scope_is_kept_as_empty_string(self) -> None:
        self.assertEqual(parse_commit("chore(): tidy").scope, "")

    def test_crlf_messages_parse_like_lf(self) -> None:
        c = parse_commit("feat(x): y\r\n\r\nBREAKING CHANGE: z\r\n")
        self.assertEqual(c.scope, "x")
        self.assertEqual(c.breaking_notes, ("z",))

    def test_non_conventional_message_is_flagged_not_raised(self) -> None:
        c = parse_commit("Update the readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:   ").conventional)

    def test_unclosed_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(api: broken").conventional)

    def test_non_conventional_message_with_breaking_footer_is_not_bumped(self) -> None:
        c = parse_commit("misc notes\n\nBREAKING CHANGE: nothing")
        self.assertFalse(c.conventional)
        self.assertIsInstance(c, ParsedCommit)
        self.assertIsNone(bump_level([c]))


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_minor_for_feature(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(cli): b"]), "1.3.0")

    def test_major_for_breaking_footer(self) -> None:
        msg = "feat: new\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", ["feat: a", msg]), "2.0.0")

    def test_major_for_bang_on_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix!: x"]), "2.0.0")

    def test_no_release_worthy_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: x", "Random message"]))

    def test_empty_commit_list_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])

    def test_result_is_independent_of_commit_order(self) -> None:
        commits = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(
            next_version("2.4.1", commits), next_version("2.4.1", list(reversed(commits)))
        )

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["Update readme", "wip"]))

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop api"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        msg = "fix: change default\n\nBREAKING CHANGE: default flipped"
        self.assertEqual(next_version("0.4.2", [msg]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli): add flag"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")

    def test_zero_x_breaking_plus_feature_still_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix!: b"]), "0.5.0")

    def test_zero_x_never_jumps_to_one_automatically(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: huge"]), "0.10.0")

    def test_zero_x_no_release_returns_none(self) -> None:
        self.assertIsNone(next_version("0.4.2", ["chore: x"]))

    def test_one_x_feature_is_still_minor(self) -> None:
        # Guards against the pre-1.0 mapping leaking into stable releases.
        self.assertEqual(next_version("1.4.2", ["feat: a"]), "1.5.0")


class TestBumpLevel(unittest.TestCase):
    def test_strongest_level_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["fix: a", "feat!: b"]), "major")

    def test_other_types_do_not_bump(self) -> None:
        self.assertIsNone(bump_level(["docs: a", "chore(ci): b", "refactor: c"]))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug",
            "feat: feature",
            "feat!: breaking feature",
            "docs: readme",
        ]
        out = render_release_notes("1.0.0", commits)
        self.assertEqual(
            out,
            "## [1.0.0]\n\n"
            "### Breaking Changes\n\n- breaking feature\n\n"
            "### Features\n\n- feature\n\n"
            "### Fixes\n\n- bug\n\n"
            "### Other Changes\n\n- tidy\n- readme\n",
        )

    def test_breaking_footer_commit_goes_under_breaking_section(self) -> None:
        out = render_release_notes("2.0.0", ["fix: x\n\nBREAKING CHANGE: y"])
        self.assertIn("### Breaking Changes\n\n- x\n", out)
        self.assertNotIn("### Fixes", out)

    def test_scoped_entries_show_scope_prefix(self) -> None:
        out = render_release_notes("1.1.0", ["feat(api): add route"])
        self.assertIn("- **api:** add route", out)

    def test_non_conventional_commits_are_listed_under_other_changes(self) -> None:
        out = render_release_notes("1.0.1", ["Quick hotfix", "fix: real"])
        self.assertIn("### Other Changes\n\n- Quick hotfix\n", out)
        self.assertNotIn("**", out.split("### Other Changes")[1])

    def test_empty_groups_are_omitted(self) -> None:
        out = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("Breaking", out)
        self.assertNotIn("Features", out)
        self.assertNotIn("Other Changes", out)

    def test_date_is_optional_and_only_added_when_given(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", ["fix: a"]).startswith("## [1.0.0]\n"))
        self.assertTrue(
            render_release_notes("1.0.0", ["fix: a"], date_iso="2024-05-01").startswith(
                "## [1.0.0] - 2024-05-01\n"
            )
        )

    def test_rendering_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b", "x y"]
        self.assertEqual(
            render_release_notes("0.1.0", commits), render_release_notes("0.1.0", list(commits))
        )

    def test_accepts_parsed_commits(self) -> None:
        out = render_release_notes("1.0.0", [parse_commit("feat(ui): menu")])
        self.assertIn("- **ui:** menu", out)

    def test_output_ends_with_single_newline(self) -> None:
        out = render_release_notes("1.0.0", ["fix: a"])
        self.assertTrue(out.endswith("- a\n"))
        self.assertFalse(out.endswith("\n\n"))


if __name__ == "__main__":
    unittest.main()
