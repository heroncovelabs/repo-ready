import unittest

from repo_ready.changelog_builder_d26o7a_056 import (
    BumpLevel,
    SemVer,
    bump_level,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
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
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer_is_detected(self) -> None:
        msg = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")
        self.assertEqual(c.subject, "new config")

    def test_breaking_hyphen_footer_is_detected(self) -> None:
        c = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "output format changed")

    def test_footer_is_not_detected_in_subject(self) -> None:
        c = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(c.breaking)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)
        self.assertEqual(c.section, "other")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_crlf_messages_are_normalized(self) -> None:
        c = parse_commit("fix: one\r\n\r\nBREAKING CHANGE: two\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "two")

    def test_parse_commits_preserves_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.subject for c in commits], ["a", "b"])


class TestSemVerBump(unittest.TestCase):
    def test_parse_accepts_leading_v(self) -> None:
        self.assertEqual(SemVer.parse("v1.2.3"), SemVer(1, 2, 3))

    def test_parse_rejects_invalid(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "01.2.3", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SemVer.parse(bad)

    def test_major_bump_from_1x_resets_lower_parts(self) -> None:
        self.assertEqual(next_version("1.4.7", [parse_commit("feat!: x")]), "2.0.0")

    def test_minor_bump_from_1x_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.7", [parse_commit("feat: x")]), "1.5.0")

    def test_patch_bump_from_1x(self) -> None:
        self.assertEqual(next_version("1.4.7", [parse_commit("fix: x")]), "1.4.8")

    def test_breaking_footer_bumps_major_from_1x(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.4.7", [parse_commit(msg)]), "2.0.0")

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat(ui): x")]), "1.1.0")
        self.assertEqual(next_version("1.0.0", [parse_commit("fix(ui): x")]), "1.0.1")

    def test_highest_level_wins(self) -> None:
        commits = parse_commits(["fix: a", "feat: b", "chore: c", "fix: d"])
        self.assertEqual(next_version("2.3.4", commits), "2.4.0")

    def test_other_commits_do_not_bump(self) -> None:
        commits = parse_commits(["docs: a", "chore: b", "Not conventional"])
        self.assertEqual(bump_level(commits), BumpLevel.NONE)
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_non_conventional_commits_do_not_bump_major(self) -> None:
        commits = parse_commits(["Overhaul everything", "feat: small"])
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat!: x")]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("0.4.2", [parse_commit(msg)]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat: x")]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("fix: x")]), "0.4.3")

    def test_zero_x_never_reaches_1_0_0_implicitly(self) -> None:
        commits = parse_commits(["feat!: a", "feat: b"])
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_zero_x_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_commits(["docs: a"])), "0.4.2")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = parse_commits(
            [
                "chore: tidy",
                "fix: bug",
                "feat: thing",
                "feat!: removed flag",
                "Plain message",
            ]
        )
        text = render_release_notes("2.0.0", commits, date="2024-05-01")
        order = [
            text.index("### Breaking Changes"),
            text.index("### Features"),
            text.index("### Fixes"),
            text.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(text.startswith("## [2.0.0] - 2024-05-01\n"))

    def test_breaking_commit_listed_only_under_breaking(self) -> None:
        text = render_release_notes("2.0.0", parse_commits(["feat!: removed flag"]))
        self.assertEqual(text.count("removed flag"), 1)
        self.assertNotIn("### Features", text)

    def test_breaking_footer_description_is_rendered(self) -> None:
        msg = "fix(cli): rename\n\nBREAKING CHANGE: --old is gone"
        text = render_release_notes("2.0.0", parse_commits([msg]))
        self.assertIn("### Breaking Changes", text)
        self.assertIn("- **cli:** --old is gone", text)

    def test_scoped_entries_are_rendered_with_scope(self) -> None:
        text = render_release_notes("1.1.0", parse_commits(["feat(api): add route"]))
        self.assertIn("- **api:** add route", text)

    def test_non_conventional_entries_go_to_other_changes(self) -> None:
        text = render_release_notes("1.0.1", parse_commits(["Fix stuff by hand"]))
        self.assertIn("### Other Changes\n\n- Fix stuff by hand\n", text)
        self.assertNotIn("### Fixes", text)

    def test_empty_sections_are_omitted(self) -> None:
        text = render_release_notes("1.0.1", parse_commits(["fix: a"]))
        self.assertNotIn("Breaking", text)
        self.assertNotIn("Features", text)
        self.assertNotIn("Other", text)

    def test_output_is_independent_of_input_order(self) -> None:
        messages = ["fix(b): two", "fix(a): one", "feat: z", "feat(q): y", "misc"]
        forward = render_release_notes("1.1.0", parse_commits(messages))
        backward = render_release_notes("1.1.0", parse_commits(reversed(messages)))
        self.assertEqual(forward, backward)

    def test_heading_without_date(self) -> None:
        self.assertTrue(render_release_notes("v0.2.0", []).startswith("## [0.2.0]\n"))

    def test_render_is_repeatable(self) -> None:
        commits = parse_commits(["feat: a", "fix: b"])
        self.assertEqual(
            render_release_notes("0.1.0", commits), render_release_notes("0.1.0", commits)
        )


if __name__ == "__main__":
    unittest.main()
