import unittest

from repo_ready.changelog_builder_d27n2_146 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_parses_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(cli): add --json flag")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "cli")
        self.assertEqual(c.subject, "add --json flag")
        self.assertFalse(c.breaking)

    def test_unscoped_commit_has_no_scope(self) -> None:
        c = parse_commit("fix: handle empty lockfile")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty lockfile")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer_marks_breaking_and_keeps_description(self) -> None:
        msg = "feat: new config format\n\nBody text here.\n\nBREAKING CHANGE: config.toml replaces config.ini"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config.toml replaces config.ini")
        self.assertEqual(c.body, "Body text here.")

    def test_breaking_hyphen_footer_is_recognized(self) -> None:
        msg = "fix: rename flag\n\nBREAKING-CHANGE: --old is gone"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "--old is gone")

    def test_multiline_breaking_footer_continuation_is_kept(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_breaking_text_mid_paragraph_is_not_a_footer(self) -> None:
        c = parse_commit("feat: x\n\nThis note says BREAKING CHANGE: maybe but mid-line.")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_non_conventional_commit_is_not_breaking_and_not_typed(self) -> None:
        c = parse_commit("Update README badges")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update README badges")

    def test_non_conventional_message_with_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("misc tweak\n\nBREAKING CHANGE: something")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_treated_as_no_scope(self) -> None:
        c = parse_commit("feat(): thing")
        self.assertIsNone(c.scope)


class NextVersionTests(unittest.TestCase):
    def test_breaking_bumps_major_for_1x(self) -> None:
        commits = [parse_commit("feat!: drop py3.8")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_breaking_footer_bumps_major_for_1x(self) -> None:
        commits = [parse_commit("fix: x\n\nBREAKING CHANGE: y"), parse_commit("feat: z")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feature_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("feat(cli): add flag")]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("fix: x")]), "1.4.3")

    def test_highest_level_wins(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b"), parse_commit("docs: c")]
        self.assertEqual(next_version("1.4.2", commits), "1.5.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = [parse_commit("docs: a"), parse_commit("Random message")]
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertIsNone(bump_level("1.0.0", [parse_commit("Add feature")]))

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        commits = [parse_commit("feat!: remove old API")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_feature_bumps_patch_not_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat: add thing")]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("fix: thing")]), "0.4.3")

    def test_zero_x_breaking_outranks_feature(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_leading_v_in_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v0.9.0", [parse_commit("feat!: x")]), "0.10.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.4", [])

    def test_result_is_independent_of_commit_order(self) -> None:
        a = parse_commit("feat: a")
        b = parse_commit("fix!: b")
        self.assertEqual(next_version("2.1.0", [a, b]), next_version("2.1.0", [b, a]))


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            parse_commit("chore: tidy"),
            parse_commit("fix: bug"),
            parse_commit("feat: feature"),
            parse_commit("feat!: breaking feature"),
            parse_commit("Plain message"),
        ]
        out = render_release_notes("2.0.0", commits, date="2024-05-01")
        order = [
            "### Breaking Changes",
            "### Features",
            "### Fixes",
            "### Other Changes",
        ]
        positions = [out.index(h) for h in order]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(out.startswith("## [2.0.0] - 2024-05-01\n"))

    def test_breaking_commit_listed_once_under_breaking(self) -> None:
        out = render_release_notes("2.0.0", [parse_commit("feat!: gone")])
        self.assertEqual(out.count("gone"), 1)
        self.assertIn("### Breaking Changes", out)
        self.assertNotIn("### Features", out)

    def test_breaking_footer_description_is_rendered(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING CHANGE: y is removed")
        out = render_release_notes("2.0.0", [c])
        self.assertIn("- x (y is removed)", out)

    def test_scope_is_rendered_bold(self) -> None:
        out = render_release_notes("1.1.0", [parse_commit("feat(cli): add flag")])
        self.assertIn("- **cli:** add flag", out)

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        commits = [parse_commit("fix(b): two"), parse_commit("fix(a): one"), parse_commit("fix: zero")]
        self.assertEqual(
            render_release_notes("1.0.1", commits),
            render_release_notes("1.0.1", list(reversed(commits))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        out = render_release_notes("1.0.1", [parse_commit("fix: x")])
        self.assertNotIn("Breaking", out)
        self.assertNotIn("Features", out)
        self.assertIn("### Fixes", out)

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        out = render_release_notes("1.0.1", [parse_commit("Tweak things")])
        self.assertIn("### Other Changes\n\n- Tweak things", out)

    def test_pre_1_breaking_still_listed_as_breaking(self) -> None:
        out = render_release_notes("0.5.0", [parse_commit("feat!: remove x")])
        self.assertIn("### Breaking Changes", out)

    def test_conventional_commit_dataclass_is_frozen(self) -> None:
        c = parse_commit("fix: x")
        self.assertIsInstance(c, ConventionalCommit)
        with self.assertRaises(Exception):
            c.type = "feat"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
