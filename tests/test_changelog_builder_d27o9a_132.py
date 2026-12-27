import unittest

from repo_ready.changelog_builder_d27o9a_132 import (
    bump_level,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(api): add paging")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add paging")
        self.assertFalse(commit.breaking)

    def test_type_without_scope(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.breaking_description, "drop legacy loader")

    def test_body_and_non_breaking_footers_are_kept(self) -> None:
        message = "fix: tidy\n\nLonger explanation\nover two lines.\n\nRefs: #12\nReviewed-by: Ann"
        commit = parse_commit(message)
        self.assertEqual(commit.body, "Longer explanation\nover two lines.")
        self.assertEqual(commit.footers, (("Refs", "#12"), ("Reviewed-by", "Ann")))
        self.assertFalse(commit.breaking)

    def test_crlf_and_surrounding_whitespace_are_normalized(self) -> None:
        commit = parse_commit("\r\n  docs: update readme  \r\n")
        self.assertEqual(commit.type, "docs")
        self.assertEqual(commit.subject, "update readme")

    def test_parse_commits_preserves_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.subject for c in commits], ["a", "b"])

    def test_breaking_footer_is_detected(self) -> None:
        message = "feat(auth): switch to tokens\n\nBREAKING CHANGE: sessions are no longer stored"
        commit = parse_commit(message)
        self.assertEqual(commit.type, "feat")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "sessions are no longer stored")
        self.assertEqual(commit.footers, (("BREAKING-CHANGE", "sessions are no longer stored"),))

    def test_hyphenated_breaking_footer_is_detected(self) -> None:
        message = "fix: rename\n\nBREAKING-CHANGE: config key renamed"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config key renamed")

    def test_multiline_breaking_footer_is_folded(self) -> None:
        message = "feat: x\n\nBREAKING CHANGE: first line\ncontinued here\nRefs: #3"
        commit = parse_commit(message)
        self.assertEqual(commit.breaking_description, "first line\ncontinued here")
        self.assertEqual(commit.footers[1], ("Refs", "#3"))

    def test_breaking_footer_in_body_is_not_a_footer(self) -> None:
        # Only the final paragraph is a footer block; a mid-body mention is text.
        message = "feat: x\n\nBREAKING CHANGE: mentioned earlier\n\nSome trailing prose."
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())


class TestBreakingFooters(unittest.TestCase):
    def test_breaking_footer_forces_major_bump(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: removed flag")]
        self.assertEqual(bump_level("2.3.4", commits), "major")
        self.assertEqual(next_version("2.3.4", commits), "3.0.0")

    def test_breaking_footer_on_non_conventional_message_is_major(self) -> None:
        commits = [parse_commit("Rewrite everything\n\nBREAKING CHANGE: new API")]
        self.assertEqual(next_version("1.4.0", commits), "2.0.0")

    def test_breaking_footer_is_listed_first_in_release_notes(self) -> None:
        commits = [
            parse_commit("feat: plain feature"),
            parse_commit("feat(api): new endpoint\n\nBREAKING CHANGE: old endpoint removed"),
        ]
        notes = render_release_notes("3.0.0", commits)
        self.assertIn("### Breaking Changes\n\n- **api:** old endpoint removed\n", notes)
        self.assertLess(notes.index("### Breaking Changes"), notes.index("### Features"))
        # The breaking commit is listed once, under Breaking Changes only.
        self.assertEqual(notes.count("new endpoint"), 0)


class TestScopedCommits(unittest.TestCase):
    def test_scope_does_not_change_bump(self) -> None:
        commits = [parse_commit("feat(ui/button): add variant")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_scope_is_rendered_in_release_notes(self) -> None:
        commits = [parse_commit("fix(parser): handle CRLF"), parse_commit("fix: plain")]
        notes = render_release_notes("1.0.1", commits)
        self.assertIn("- **parser:** handle CRLF\n- plain\n", notes)

    def test_empty_scope_parentheses_are_not_conventional(self) -> None:
        commit = parse_commit("feat(): nothing")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)


class TestNonConventionalCommits(unittest.TestCase):
    def test_free_form_message_is_not_conventional(self) -> None:
        commit = parse_commit("Update the README")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertFalse(commit.breaking)

    def test_empty_message_does_not_raise(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("wip"), parse_commit("Merge branch 'main'")]
        self.assertIsNone(bump_level("1.0.0", commits))
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        commits = [parse_commit("misc cleanup"), parse_commit("feat: real feature")]
        notes = render_release_notes("1.1.0", commits)
        self.assertIn("### Features\n\n- real feature\n", notes)
        self.assertIn("### Other Changes\n\n- misc cleanup\n", notes)


class TestPreOneBumps(unittest.TestCase):
    def test_breaking_change_bumps_minor_in_0x(self) -> None:
        commits = [parse_commit("feat!: new config format")]
        self.assertEqual(bump_level("0.4.2", commits), "minor")
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_breaking_footer_bumps_minor_in_0x(self) -> None:
        commits = [parse_commit("fix: x\n\nBREAKING CHANGE: y")]
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_feat_bumps_minor_in_0x(self) -> None:
        commits = [parse_commit("feat: thing")]
        self.assertEqual(next_version("0.2.5", commits), "0.3.0")

    def test_fix_bumps_patch_in_0x(self) -> None:
        commits = [parse_commit("fix: thing")]
        self.assertEqual(next_version("0.2.5", commits), "0.2.6")

    def test_0x_never_jumps_to_1_0_0_on_its_own(self) -> None:
        commits = [parse_commit("feat!: a"), parse_commit("feat: b"), parse_commit("fix: c")]
        self.assertEqual(next_version("0.0.0", commits), "0.1.0")

    def test_breaking_change_bumps_major_from_1x(self) -> None:
        commits = [parse_commit("feat!: a")]
        self.assertEqual(next_version("1.0.0", commits), "2.0.0")

    def test_0x_zero_patch_bump_with_fix(self) -> None:
        self.assertEqual(next_version("0.0.0", [parse_commit("fix: a")]), "0.0.1")


class TestNextVersion(unittest.TestCase):
    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("feat!: x")]), "2.0.0")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("feat: x")]), "1.3.0")

    def test_patch_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: x")]), "1.2.4")

    def test_highest_bump_wins_regardless_of_order(self) -> None:
        messages = ["fix: a", "feat: b", "fix(x): c"]
        forward = next_version("1.0.0", messages)
        backward = next_version("1.0.0", list(reversed(messages)))
        self.assertEqual(forward, "1.1.0")
        self.assertEqual(forward, backward)

    def test_accepts_v_prefix(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("fix: a")]), "1.0.1")

    def test_invalid_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])
        with self.assertRaises(ValueError):
            parse_version("1.0.0-rc1")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            parse_commit("chore: bump deps"),
            parse_commit("fix: bug"),
            parse_commit("feat: feature"),
            parse_commit("feat!: breaking"),
        ]
        notes = render_release_notes("2.0.0", commits, date="2024-05-01")
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking\n"
            "\n"
            "### Features\n"
            "\n"
            "- feature\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- bug\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
        )
        self.assertEqual(notes, expected)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: only")])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Other", notes)
        self.assertEqual(notes, "## [1.0.1]\n\n### Bug Fixes\n\n- only\n")

    def test_output_is_deterministic_and_keeps_input_order_within_group(self) -> None:
        messages = ["fix: second", "fix: first"]
        first = render_release_notes("1.0.1", parse_commits(messages))
        second = render_release_notes("1.0.1", parse_commits(messages))
        self.assertEqual(first, second)
        self.assertLess(first.index("second"), first.index("first"))

    def test_no_commits_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## [0.1.0]\n")


if __name__ == "__main__":
    unittest.main()
