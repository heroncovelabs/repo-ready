import unittest

from repo_ready.changelog_builder_d27n2_118 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_and_subject(self) -> None:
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

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertFalse(c.breaking_footer)

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix: change config\n\nBody text here.\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertTrue(c.breaking_footer)
        self.assertEqual(c.body, "Body text here.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config keys renamed"),))

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertTrue(c.breaking_footer)

    def test_breaking_footer_continuation_lines(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.footers, (("BREAKING CHANGE", "first line\nsecond line"),))

    def test_breaking_text_in_body_without_footer_is_not_breaking(self) -> None:
        c = parse_commit("feat: x\n\nThe BREAKING CHANGE word appears mid-line.")
        self.assertFalse(c.breaking)

    def test_other_footers_are_kept_but_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #12\nReviewed-by: Ann")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#12"), ("Reviewed-by", "Ann")))

    def test_crlf_messages_are_normalised(self) -> None:
        c = parse_commit("feat(ui): new button\r\n\r\nBREAKING CHANGE: colour moved\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.subject, "new button")

    def test_non_conventional_message_is_not_conventional(self) -> None:
        c = parse_commit("Update the readme\n\nMore detail.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): something").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_non_conventional_breaking_footer_still_not_releasable(self) -> None:
        c = parse_commit("just words\n\nBREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertEqual(bump_level(["just words\n\nBREAKING CHANGE: nope"]), None)


class TestParseVersion(unittest.TestCase):
    def test_plain_and_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_invalid_versions_raise(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestBumpLevel(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        self.assertEqual(bump_level(["feat: a"]), "minor")

    def test_fix_is_patch(self) -> None:
        self.assertEqual(bump_level(["fix: a"]), "patch")

    def test_breaking_is_major(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat!: b"]), "major")

    def test_highest_level_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "fix: c"]), "minor")

    def test_docs_and_chore_do_not_release(self) -> None:
        self.assertIsNone(bump_level(["docs: a", "chore(ci): b", "refactor: c"]))

    def test_non_conventional_does_not_release(self) -> None:
        self.assertIsNone(bump_level(["Fix the thing", "wip"]))


class TestNextVersion(unittest.TestCase):
    def test_stable_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")

    def test_breaking_footer_bumps_major_from_stable(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_scoped_commit_bumps_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(core): a"]), "1.3.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_zero_x_never_reaches_one_zero_zero_automatically(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: a", "feat: b"]), "0.10.0")
        self.assertNotEqual(next_version("0.0.9", ["feat!: a"]), "1.0.0")

    def test_no_releasable_commits_returns_base(self) -> None:
        self.assertEqual(next_version("0.4.2", ["docs: x", "Random text"]), "0.4.2")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_result_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b", "chore: c"]
        self.assertEqual(next_version("0.1.0", commits), next_version("0.1.0", list(commits)))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            "fix: crash on start",
            "chore: bump deps",
            "feat(ui): dark mode",
            "docs: typo",
            "feat!: remove legacy api",
            "Random message",
            "fix(db): index",
            "feat: export csv",
        ]
        out = render_release_notes("2.0.0", commits, date="2026-01-02")
        expected = (
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- remove legacy api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui:** dark mode\n"
            "- export csv\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "- **db:** index\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
            "- typo\n"
            "- Random message\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_footer_listed_under_breaking_only(self) -> None:
        out = render_release_notes("0.5.0", ["fix: a\n\nBREAKING CHANGE: b"])
        self.assertIn("### BREAKING CHANGES\n\n- a\n", out)
        self.assertNotIn("### Bug Fixes", out)

    def test_empty_groups_are_omitted(self) -> None:
        out = render_release_notes("0.4.3", ["feat: a"])
        self.assertNotIn("BREAKING", out)
        self.assertNotIn("Bug Fixes", out)
        self.assertNotIn("Other Changes", out)

    def test_no_commits_renders_placeholder(self) -> None:
        out = render_release_notes("0.4.2", [])
        self.assertEqual(out, "## [0.4.2]\n\nNo notable changes.\n")

    def test_output_is_deterministic(self) -> None:
        commits = ["feat: b", "fix: a", "feat: c"]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", list(commits)))


if __name__ == "__main__":
    unittest.main()
