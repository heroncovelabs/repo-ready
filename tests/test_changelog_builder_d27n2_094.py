from __future__ import annotations

import unittest

from repo_ready.changelog_builder_d27n2_094 import (
    bump_level,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scoped_commit(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "drop v1 endpoints")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "feat: new config\n\nBody text here.\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config keys renamed",))
        self.assertEqual(c.body, "Body text here.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config keys renamed"),))

    def test_breaking_change_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("y",))

    def test_breaking_footer_continuation_lines_are_folded(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\n  second line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_notes, ("first line\nsecond line",))

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        c = parse_commit("feat: x\n\nbreaking change: not special")
        self.assertFalse(c.breaking)

    def test_non_breaking_footer_is_kept_but_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #123")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#123"),))

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nMore detail.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)
        self.assertEqual(c.body, "More detail.")

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: removed flag")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:nothing").conventional)

    def test_crlf_messages_parse(self) -> None:
        c = parse_commit("fix(core): x\r\n\r\nBREAKING CHANGE: y\r\n")
        self.assertEqual(c.scope, "core")
        self.assertTrue(c.breaking)

    def test_parse_commits_preserves_order(self) -> None:
        cs = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in cs], ["fix", "feat"])


class VersionParsingTests(unittest.TestCase):
    def test_parse_version_accepts_v_prefix(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))

    def test_parse_version_rejects_garbage(self) -> None:
        for bad in ("1.2", "a.b.c", "1.2.3-rc1", "01.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


class NextVersionTests(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["fix: a"])), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["feat: a", "fix: b"])), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        cs = parse_commits(["feat: a", "fix!: b", "fix: c"])
        self.assertEqual(next_version("1.2.3", cs), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        cs = parse_commits(["fix: a\n\nBREAKING CHANGE: gone"])
        self.assertEqual(next_version("1.2.3", cs), "2.0.0")

    def test_scoped_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("2.0.0", parse_commits(["feat(ui): x"])), "2.1.0")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["random words"])), "1.2.3")

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["docs: x", "chore: y"])), "1.2.3")

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_commits(["fix!: x"])), "0.5.0")

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_commits(["feat: x"])), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_commits(["fix: x"])), "0.4.3")

    def test_zero_x_breaking_wins_over_feat(self) -> None:
        cs = parse_commits(["feat: a", "feat: b\n\nBREAKING CHANGE: c"])
        self.assertEqual(next_version("0.4.2", cs), "0.5.0")

    def test_leaving_zero_major_requires_a_real_major_base(self) -> None:
        # 1.0.0 is the first stable release; breaking changes from it bump to 2.0.0.
        self.assertEqual(next_version("1.0.0", parse_commits(["fix!: x"])), "2.0.0")

    def test_bump_level_levels(self) -> None:
        self.assertIsNone(bump_level(parse_commits(["docs: x"]), "1.0.0"))
        self.assertEqual(bump_level(parse_commits(["fix: x"]), "1.0.0"), "patch")
        self.assertEqual(bump_level(parse_commits(["feat: x"]), "1.0.0"), "minor")
        self.assertEqual(bump_level(parse_commits(["feat!: x"]), "1.0.0"), "major")
        self.assertEqual(bump_level(parse_commits(["feat!: x"]), "0.9.0"), "minor")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("nope", [])


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        cs = parse_commits(
            [
                "docs: update guide",
                "fix: crash on start",
                "feat: add export",
                "feat(api)!: drop v1",
                "random commit",
            ]
        )
        out = render_release_notes("2.0.0", cs, date="2026-01-02")
        expected = (
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update guide\n"
            "- random commit\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_footer_notes_are_listed(self) -> None:
        cs = parse_commits(["fix(core): x\n\nBREAKING CHANGE: API renamed"])
        out = render_release_notes("2.0.0", cs)
        self.assertIn("### Breaking Changes\n\n- **core:** x\n  - BREAKING CHANGE: API renamed\n", out)
        self.assertNotIn("Bug Fixes", out)

    def test_breaking_commit_not_repeated_in_type_section(self) -> None:
        out = render_release_notes("1.0.0", parse_commits(["feat!: x"]))
        self.assertEqual(out.count("x"), 1)
        self.assertNotIn("### Features", out)

    def test_output_is_deterministic(self) -> None:
        msgs = ["fix: b", "feat: a", "feat: c"]
        first = render_release_notes("1.1.0", parse_commits(msgs), date="2026-01-01")
        second = render_release_notes("1.1.0", parse_commits(msgs), date="2026-01-01")
        self.assertEqual(first, second)

    def test_no_date_heading(self) -> None:
        out = render_release_notes("v0.1.0", parse_commits(["fix: x"]))
        self.assertTrue(out.startswith("## [0.1.0]\n"))

    def test_empty_release_has_only_heading(self) -> None:
        self.assertEqual(render_release_notes("0.1.1", []), "## [0.1.1]\n")

    def test_non_conventional_goes_to_other(self) -> None:
        out = render_release_notes("1.0.1", parse_commits(["Plain message"]))
        self.assertIn("### Other Changes\n\n- Plain message\n", out)


if __name__ == "__main__":
    unittest.main()
