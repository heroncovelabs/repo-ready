import unittest

from repo_ready.changelog_builder_d27o9b_020 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(parser): add streaming support")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add streaming support")
        self.assertFalse(c.breaking)

    def test_type_without_scope(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: upper").type, "fix")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.conventional)
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix(core): change default\n\nBody text.\n\nBREAKING CHANGE: config key renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config key renamed")
        self.assertIn(("BREAKING CHANGE", "config key renamed"), c.footers)

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "removed flag")

    def test_other_footers_are_collected(self) -> None:
        c = parse_commit("fix: x\n\nReviewed-by: Ann\nRefs #12")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Ann"), ("Refs", "12")))

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        c = parse_commit("fix: x\nBREAKING CHANGE: no blank line before it\n\nmore")
        self.assertFalse(c.breaking)

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: lowercase is not the footer")
        self.assertFalse(c.breaking)

    def test_crlf_messages_are_normalised(self) -> None:
        c = parse_commit("feat(a): b\r\n\r\nBREAKING CHANGE: c\r\n")
        self.assertEqual(c.scope, "a")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "c")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the README\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update the README")

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:nospace").conventional)

    def test_non_conventional_breaking_bang_is_ignored_for_bumps(self) -> None:
        self.assertIsNone(bump_level(["Drop stuff!: now"]))


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_for_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_major_for_breaking_footer(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_major_for_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: gone"]), "2.0.0")

    def test_highest_bump_wins(self) -> None:
        commits = ["fix: a", "feat: b", "chore: c", "feat!: d", "fix: e"]
        self.assertEqual(next_version("3.4.5", commits), "4.0.0")

    def test_other_types_do_not_release(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["chore: a", "docs: b", "ci: c"]))

    def test_no_commits_is_no_release(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_non_conventional_commits_do_not_release(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["Update stuff", "WIP"]))

    def test_v_prefix_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(ValueError):
            parse_version("1.2.3-rc.1")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: gone"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_zero_x_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(ui): new"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_zero_x_breaking_beats_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a", "feat: b", "feat!: c"]), "0.5.0")

    def test_zero_x_no_release_returns_none(self) -> None:
        self.assertIsNone(next_version("0.4.2", ["docs: a"]))

    def test_one_zero_zero_is_not_pre_one(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: a"]), "2.0.0")

    def test_bump_level_ranking(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["fix: a"]), "patch")
        self.assertIsNone(bump_level(["ci: a"]))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_fixed_order(self) -> None:
        commits = [
            "chore: tooling",
            "fix: bug one",
            "feat: feature one",
            "feat!: breaking one",
            "Plain message",
        ]
        out = render_release_notes("1.1.0", commits)
        expected = (
            "## [1.1.0]\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- breaking one\n"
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
            "- tooling\n"
            "- Plain message\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_commit_listed_once(self) -> None:
        out = render_release_notes("2.0.0", ["feat: a\n\nBREAKING CHANGE: b"])
        self.assertEqual(out.count("### BREAKING CHANGES"), 1)
        self.assertEqual(out.count("- a (b)"), 1)
        self.assertNotIn("### Features", out)

    def test_scope_rendered_in_bold(self) -> None:
        out = render_release_notes("1.0.1", ["fix(parser): trim input"])
        self.assertIn("- **parser**: trim input", out)

    def test_breaking_description_rendered(self) -> None:
        out = render_release_notes("2.0.0", ["feat(api)!: drop v1"])
        self.assertIn("- **api**: drop v1", out)
        self.assertIn("### BREAKING CHANGES", out)

    def test_empty_sections_omitted(self) -> None:
        out = render_release_notes("1.0.1", ["fix: only a fix"])
        self.assertNotIn("BREAKING", out)
        self.assertNotIn("Features", out)
        self.assertNotIn("Other Changes", out)
        self.assertIn("### Bug Fixes", out)

    def test_date_in_heading(self) -> None:
        out = render_release_notes("1.0.0", ["fix: a"], date="2024-01-31")
        self.assertTrue(out.startswith("## [1.0.0] - 2024-01-31\n"))

    def test_deterministic_and_order_preserved(self) -> None:
        commits = ["fix: b", "fix: a", "feat: z", "feat: y"]
        first = render_release_notes("1.0.0", commits)
        self.assertEqual(first, render_release_notes("1.0.0", commits))
        self.assertLess(first.index("- z"), first.index("- y"))
        self.assertLess(first.index("- b"), first.index("- a"))

    def test_ends_with_single_newline(self) -> None:
        out = render_release_notes("1.0.0", ["fix: a"])
        self.assertTrue(out.endswith("- a\n"))
        self.assertFalse(out.endswith("\n\n"))

    def test_empty_commit_list(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## [1.0.0]\n")


if __name__ == "__main__":
    unittest.main()
