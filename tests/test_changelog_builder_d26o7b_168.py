import unittest

from repo_ready.changelog_builder_d26o7b_168 import (
    determine_bump,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_plain_header_yields_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())

    def test_type_is_lowercased_and_subject_is_trimmed(self) -> None:
        commit = parse_commit("  FIX:   handle empty input  ")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.subject, "handle empty input")

    def test_body_and_footers_are_separated(self) -> None:
        message = "fix: crash on start\n\nLonger explanation\nover two lines.\n\nReviewed-by: Ann\nRefs: #12"
        commit = parse_commit(message)
        self.assertEqual(commit.body, "Longer explanation\nover two lines.")
        self.assertEqual(commit.footers, (("Reviewed-by", "Ann"), ("Refs", "#12")))
        self.assertFalse(commit.breaking)

    def test_crlf_line_endings_are_accepted(self) -> None:
        commit = parse_commit("feat: one\r\n\r\nBody text\r\n")
        self.assertEqual(commit.subject, "one")
        self.assertEqual(commit.body, "Body text")

    def test_breaking_footer_marks_commit_breaking(self) -> None:
        message = "feat(api): drop v1 endpoints\n\nBREAKING CHANGE: /v1 is gone, use /v2"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "/v1 is gone, use /v2")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")

    def test_hyphenated_breaking_footer_is_recognised(self) -> None:
        commit = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old removed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "--old removed")
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "--old removed"),))

    def test_multiline_breaking_footer_keeps_continuation_lines(self) -> None:
        message = "feat: new config\n\nBREAKING CHANGE: config format changed\nsee migration guide"
        commit = parse_commit(message)
        self.assertEqual(commit.breaking_description, "config format changed\nsee migration guide")

    def test_bang_marker_marks_commit_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(core)!: rename Engine to Runner")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "core")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        message = "feat: thing\n\nBREAKING CHANGE: mentioned in prose\nmore prose\n\nClosing paragraph."
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertIn("BREAKING CHANGE", commit.body)

    def test_footer_only_message_without_blank_line_is_still_a_footer(self) -> None:
        commit = parse_commit("feat: quick\nBREAKING CHANGE: gone")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "")

    def test_scoped_commit_keeps_scope(self) -> None:
        commit = parse_commit("docs(readme): fix typo")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "docs")
        self.assertEqual(commit.scope, "readme")
        self.assertEqual(commit.subject, "fix typo")
        self.assertFalse(commit.breaking)

    def test_scope_with_spaces_and_slashes_is_kept(self) -> None:
        commit = parse_commit("fix(ui/login form): focus ring")
        self.assertEqual(commit.scope, "ui/login form")

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): nothing").conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_description_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:   ").conventional)

    def test_non_conventional_message_is_flagged(self) -> None:
        commit = parse_commit("Update the README\n\nBody here")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message_with_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("merge branch main\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message_is_non_conventional(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")

    def test_parse_commits_preserves_order(self) -> None:
        parsed = parse_commits(["fix: a", "nope", "feat!: b"])
        self.assertEqual([c.conventional for c in parsed], [True, False, True])
        self.assertEqual([c.subject for c in parsed], ["a", "nope", "b"])


class DetermineBumpTests(unittest.TestCase):
    def test_no_commits_gives_no_bump(self) -> None:
        self.assertIsNone(determine_bump([]))

    def test_non_releasable_types_give_no_bump(self) -> None:
        self.assertIsNone(determine_bump(parse_commits(["docs: a", "chore: b", "ci(x): c"])))

    def test_non_conventional_commits_give_no_bump(self) -> None:
        self.assertIsNone(determine_bump(parse_commits(["misc work", "BREAKING CHANGE: x"])))

    def test_fix_gives_patch(self) -> None:
        self.assertEqual(determine_bump(parse_commits(["fix: a"])), "patch")

    def test_feat_gives_minor(self) -> None:
        self.assertEqual(determine_bump(parse_commits(["fix: a", "feat: b"])), "minor")

    def test_breaking_gives_major_even_with_feat(self) -> None:
        self.assertEqual(determine_bump(parse_commits(["feat: a", "fix!: b"])), "major")

    def test_breaking_footer_gives_major(self) -> None:
        self.assertEqual(determine_bump(parse_commits(["chore: a\n\nBREAKING CHANGE: b"])), "major")


class NextVersionTests(unittest.TestCase):
    def test_patch_bump_on_stable_version(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["fix: a"])), "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["feat: a", "fix: b"])), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["feat(api)!: a"])), "2.0.0")

    def test_v_prefix_on_base_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.0.0", parse_commits(["fix: a"])), "1.0.1")

    def test_no_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", parse_commits(["docs: a", "random"])))

    def test_invalid_base_version_is_rejected(self) -> None:
        for bad in ["1.2", "1.2.3-rc1", "01.2.3", "a.b.c", ""]:
            with self.subTest(base=bad), self.assertRaises(ValueError):
                next_version(bad, parse_commits(["fix: a"]))

    def test_breaking_change_on_0x_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.2.3", parse_commits(["feat!: drop x"])), "0.3.0")

    def test_breaking_footer_on_0x_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", parse_commits(["fix: a\n\nBREAKING CHANGE: b"])), "0.3.0")

    def test_feat_on_0x_bumps_patch_not_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", parse_commits(["feat: a"])), "0.2.4")

    def test_fix_on_0x_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", parse_commits(["fix: a"])), "0.2.4")

    def test_0x_breaking_and_feat_together_bump_minor_once(self) -> None:
        self.assertEqual(next_version("0.2.3", parse_commits(["feat: a", "fix!: b"])), "0.3.0")

    def test_0x_without_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("0.2.3", parse_commits(["ci: a"])))

    def test_stable_version_after_zero_major_uses_normal_rules(self) -> None:
        self.assertEqual(next_version("1.0.0", parse_commits(["feat!: a"])), "2.0.0")


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = parse_commits(
            [
                "chore: tidy",
                "fix: bug one",
                "feat: feature one",
                "feat(api)!: breaking one",
                "not conventional at all",
            ]
        )
        notes = render_release_notes(commits, "2.0.0", "2024-05-01")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2024-05-01\n\n"
            "### BREAKING CHANGES\n\n"
            "- **api:** breaking one\n\n"
            "### Features\n\n"
            "- feature one\n\n"
            "### Bug Fixes\n\n"
            "- bug one\n\n"
            "### Other Changes\n\n"
            "- not conventional at all\n"
            "- chore: tidy\n",
        )

    def test_breaking_commit_appears_only_in_breaking_section(self) -> None:
        notes = render_release_notes(parse_commits(["feat: x\n\nBREAKING CHANGE: y"]), "1.0.0")
        self.assertEqual(notes.count("- x"), 1)
        self.assertIn("### BREAKING CHANGES", notes)
        self.assertNotIn("### Features", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes(parse_commits(["fix: only fix"]), "0.1.1")
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- only fix\n")

    def test_no_date_leaves_heading_bare(self) -> None:
        self.assertTrue(render_release_notes([], "0.1.0").startswith("## 0.1.0\n"))

    def test_entries_are_sorted_deterministically(self) -> None:
        forward = parse_commits(["fix(b): two", "fix(a): one", "fix: zero"])
        reverse = list(reversed(forward))
        self.assertEqual(render_release_notes(forward, "1.0.1"), render_release_notes(reverse, "1.0.1"))
        self.assertEqual(
            render_release_notes(forward, "1.0.1"),
            "## 1.0.1\n\n### Bug Fixes\n\n- zero\n- **a:** one\n- **b:** two\n",
        )

    def test_output_is_stable_across_calls(self) -> None:
        commits = parse_commits(["feat: a", "fix: b"])
        self.assertEqual(render_release_notes(commits, "1.1.0"), render_release_notes(commits, "1.1.0"))


if __name__ == "__main__":
    unittest.main()
