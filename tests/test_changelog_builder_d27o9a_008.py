import unittest

from repo_ready.changelog_builder_d27o9a_008 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(cli): add --json flag")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "cli")
        self.assertEqual(c.subject, "add --json flag")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        c = parse_commit("Fix: handle empty lockfile")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)

    def test_body_is_kept_separate_from_subject(self) -> None:
        c = parse_commit("fix: one\r\n\r\nlonger explanation\r\n")
        self.assertEqual(c.subject, "one")
        self.assertEqual(c.body, "longer explanation")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_change_footer_marks_breaking_and_keeps_note(self) -> None:
        msg = "feat: new parser\n\nSome body text.\n\nBREAKING CHANGE: the old flag is removed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.breaking_notes, ("the old flag is removed",))

    def test_hyphenated_breaking_change_footer_is_recognised(self) -> None:
        c = parse_commit("fix: tighten parsing\n\nBREAKING-CHANGE: configs must be quoted")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("configs must be quoted",))

    def test_breaking_footer_continuation_lines_join_the_note(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first part\nsecond part\n\nRefs: #12"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_notes, ("first part second part",))

    def test_non_conventional_message_has_no_type_and_is_not_breaking(self) -> None:
        c = parse_commit("Update the README\n\nBREAKING CHANGE: nothing happens")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the README")
        self.assertFalse(c.breaking)

    def test_header_without_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_empty_message(self) -> None:
        c = parse_commit("\n  \n")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")
        self.assertIsInstance(c, ParsedCommit)


class TestParseVersion(unittest.TestCase):
    def test_accepts_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_non_semver(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_breaking_footer_bumps_major_from_1x(self) -> None:
        commits = ["fix: a", "feat: b\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_bang_bumps_major_from_1x(self) -> None:
        self.assertEqual(next_version("1.4.2", ["chore(api)!: drop v1"]), "2.0.0")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(x): b"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: readme", "Random message"]), "1.4.2")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertIsNone(bump_level(["Add feature", "BREAKING CHANGE: nope"]))

    def test_zero_x_breaking_change_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove flag"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor_not_major(self) -> None:
        commits = ["feat: new api\n\nBREAKING CHANGE: renamed"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_feat_bumps_patch_not_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli): add flag"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: edge case"]), "0.4.3")

    def test_zero_x_breaking_outranks_feat_and_fix(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.9", ["fix!: x"]), "0.1.0")

    def test_one_point_zero_breaking_is_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_bump_level_names(self) -> None:
        self.assertEqual(bump_level(["feat!: x"], major_version=0), "minor")
        self.assertEqual(bump_level(["feat!: x"], major_version=3), "major")
        self.assertEqual(bump_level(["feat: x"], major_version=0), "patch")
        self.assertEqual(bump_level(["feat: x"], major_version=3), "minor")
        self.assertEqual(bump_level(["fix: x"], major_version=0), "patch")
        self.assertIsNone(bump_level(["ci: x"], major_version=0))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order_regardless_of_input_order(self) -> None:
        commits = [
            "docs: readme",
            "fix: edge case",
            "feat(cli): add flag",
            "refactor!: drop old api",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "- drop old api\n"
            "\n"
            "### Features\n"
            "- **cli:** add flag\n"
            "\n"
            "### Fixes\n"
            "- edge case\n"
            "\n"
            "### Other Changes\n"
            "- readme\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_breaking_footer_is_listed_under_breaking_with_note(self) -> None:
        out = render_release_notes(
            "2.0.0", ["feat(core): new engine\n\nBREAKING CHANGE: config moved"]
        )
        self.assertIn("### Breaking Changes\n- **core:** new engine\n  - BREAKING CHANGE: config moved", out)
        self.assertNotIn("### Features", out)

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        out = render_release_notes("0.4.3", ["Tidy up the repo", "fix: real fix"])
        self.assertIn("### Fixes\n- real fix", out)
        self.assertIn("### Other Changes\n- Tidy up the repo", out)

    def test_empty_sections_are_omitted_and_date_is_optional(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## [0.1.0]\n")
        out = render_release_notes("0.1.0", ["fix: x"], date="2024-05-01")
        self.assertTrue(out.startswith("## [0.1.0] - 2024-05-01\n"))
        self.assertNotIn("Breaking", out)

    def test_rendering_is_deterministic(self) -> None:
        commits = ["feat: a", "fix(x): b", "chore: c"]
        self.assertEqual(
            render_release_notes("1.0.1", commits), render_release_notes("1.0.1", list(commits))
        )

    def test_rejects_invalid_version_heading(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("latest", ["fix: x"])


if __name__ == "__main__":
    unittest.main()
