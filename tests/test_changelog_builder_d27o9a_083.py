import unittest

from repo_ready.changelog_builder_d27o9a_083 import (
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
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

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        c = parse_commit("FIX: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_body_is_kept_separate_from_subject(self) -> None:
        c = parse_commit("fix: trim whitespace\n\nLonger explanation\nover two lines.")
        self.assertEqual(c.subject, "trim whitespace")
        self.assertEqual(c.body, "Longer explanation\nover two lines.")
        self.assertEqual(c.footers, ())

    def test_crlf_messages_parse_the_same(self) -> None:
        c = parse_commit("feat: one\r\n\r\nBREAKING CHANGE: two\r\n")
        self.assertEqual(c.subject, "one")
        self.assertEqual(c.breaking_notes, ("two",))

    def test_non_conventional_message_is_not_rejected(self) -> None:
        c = parse_commit("Update the readme\n\nmore text")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_unknown_type_with_bang_is_conventional_and_breaking(self) -> None:
        c = parse_commit("Wow!: this is a breaking header")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "wow")
        self.assertTrue(c.breaking)

    def test_unknown_type_without_bang_releases_nothing(self) -> None:
        c = parse_commit("wow: nothing special")
        self.assertTrue(c.conventional)
        self.assertFalse(c.breaking)
        self.assertEqual(next_version("1.2.3", [c]), "1.2.3")

    def test_header_without_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)


class TestBreakingChanges(unittest.TestCase):
    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.breaking_notes, ())

    def test_bang_with_scope_marks_breaking(self) -> None:
        c = parse_commit("refactor(api)!: rename endpoint")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: change default\n\nBREAKING CHANGE: default is now strict")
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.breaking_notes, ("default is now strict",))

    def test_breaking_hyphen_footer_is_accepted(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("removed y",))

    def test_breaking_footer_is_case_sensitive(self) -> None:
        c = parse_commit("feat: x\n\nbreaking change: lower case is not a footer")
        self.assertFalse(c.breaking)

    def test_footer_without_blank_separator_is_not_a_footer(self) -> None:
        c = parse_commit("feat: x\nBREAKING CHANGE: glued to header")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_other_footers_are_collected(self) -> None:
        c = parse_commit("fix: x\n\nReviewed-by: Ann\nCloses #12")
        self.assertEqual(c.footers, (("REVIEWED-BY", "Ann"), ("CLOSES", "12")))
        self.assertFalse(c.breaking)

    def test_breaking_change_major_bump_on_stable_version(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix!: x"]), "2.0.0")
        self.assertEqual(next_version("1.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_breaking_change_outranks_feature_and_fix(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(determine_bump(commits, "1.2.3"), "major")
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")


class TestNextVersion(unittest.TestCase):
    def test_feature_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x"]), "1.3.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feature_outranks_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b", "fix: c"]), "1.3.0")

    def test_other_types_release_nothing(self) -> None:
        self.assertEqual(determine_bump(["docs: a", "chore: b"], "1.2.3"), None)
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b"]), "1.2.3")

    def test_non_conventional_commits_release_nothing(self) -> None:
        self.assertEqual(next_version("1.2.3", ["misc edit", "Merge branch x"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("3.0.1", []), "3.0.1")

    def test_v_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ["1.2", "1.2.3-rc1", "a.b.c", "01.2.3"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_accepts_already_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")


class TestPreOneRules(unittest.TestCase):
    def test_breaking_change_bumps_minor_on_zero_x(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: drop x"]), "0.3.0")

    def test_breaking_footer_bumps_minor_on_zero_x(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "0.3.0")

    def test_feature_bumps_minor_on_zero_x(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: x"]), "0.3.0")

    def test_fix_bumps_patch_on_zero_x(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: x"]), "0.2.4")

    def test_breaking_and_fix_on_zero_x_bumps_minor_only_once(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a", "feat!: b"]), "0.3.0")

    def test_zero_x_never_jumps_to_one_without_explicit_major(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: huge"]), "0.10.0")

    def test_zero_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.4", ["fix!: x"]), "0.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "docs: update guide",
            "fix: crash on empty",
            "feat: add export",
            "feat!: drop legacy api",
            "chore: bump tooling",
        ]
        notes = render_release_notes("2.0.0", commits, date="2024-05-01")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2024-05-01\n\n"
            "### Breaking Changes\n\n"
            "- drop legacy api\n\n"
            "### Features\n\n"
            "- add export\n\n"
            "### Bug Fixes\n\n"
            "- crash on empty\n\n"
            "### Other Changes\n\n"
            "- update guide\n"
            "- bump tooling\n",
        )

    def test_breaking_footer_commit_lands_in_breaking_section_once(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: a\n\nBREAKING CHANGE: b"])
        self.assertEqual(notes.count("- a"), 1)
        self.assertIn("### Breaking Changes\n\n- a\n", notes)
        self.assertNotIn("### Features", notes)

    def test_scoped_entries_are_bolded_with_scope(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(cli): add flag", "fix: plain"])
        self.assertIn("- **cli:** add flag", notes)
        self.assertIn("- plain", notes)

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        notes = render_release_notes("1.0.1", ["Tidy the README"])
        self.assertEqual(notes, "## 1.0.1\n\n### Other Changes\n\n- Tidy the README\n")

    def test_empty_sections_are_omitted_and_no_date_means_plain_heading(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only fix"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- only fix\n")

    def test_output_is_deterministic(self) -> None:
        commits = ["fix: b", "feat: a", "feat(x): c"]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits))

    def test_render_keeps_input_order_within_section(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: second", "feat: first"])
        self.assertLess(notes.index("second"), notes.index("first"))

    def test_render_rejects_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("latest", ["fix: x"])


if __name__ == "__main__":
    unittest.main()
