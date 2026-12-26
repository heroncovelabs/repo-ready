import unittest

from repo_ready.changelog_builder_d26o7b_083 import (
    bump_kind,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertTrue(c.conventional)

    def test_scope_is_captured(self) -> None:
        c = parse_commit("feat(parser): add footer support")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add footer support")
        self.assertFalse(c.breaking)

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ())
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix: change default\n\nBody text here.\n\nBREAKING CHANGE: default is now strict"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("default is now strict",))
        self.assertEqual(c.body, "Body text here.")
        self.assertEqual(c.subject, "change default")

    def test_breaking_hyphen_footer_and_multiline_value(self) -> None:
        msg = (
            "refactor(core): rename config\n\n"
            "BREAKING-CHANGE: config key renamed\n"
            "  from foo to bar\n"
            "Reviewed-by: Someone"
        )
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config key renamed\nfrom foo to bar",))

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        c = parse_commit("fix: thing\n\nbreaking change: not really")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the README\n\nMore detail.")
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the README")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: removed flag")
        self.assertIsNone(c.type)
        self.assertTrue(c.breaking)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for msg in ["feat:missing space", "feat(): empty scope", "feat(x) subject", ": nothing"]:
            with self.subTest(msg=msg):
                self.assertIsNone(parse_commit(msg).type)

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n ")

    def test_parse_commits_preserves_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in commits], ["fix", "feat"])


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["fix: a"])), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_commits(["feat: a", "fix: b"])), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        commits = parse_commits(["feat: a", "fix!: b"])
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = parse_commits(["chore: x\n\nBREAKING CHANGE: gone"])
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        commits = parse_commits(["docs: readme", "Random message"])
        self.assertIsNone(bump_kind(commits, "1.2.3"))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("3.4.5", []), "3.4.5")

    def test_scoped_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.0.0", parse_commits(["feat(ui): button"])), "1.1.0")

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        commits = parse_commits(["feat!: remove legacy api"])
        self.assertEqual(bump_kind(commits, "0.4.2"), "minor")
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commits = parse_commits(["fix: x\n\nBREAKING CHANGE: changed"])
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_commits(["feat: a"])), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_commits(["fix: a"])), "0.4.3")

    def test_zero_x_breaking_overrides_feat_and_fix(self) -> None:
        commits = parse_commits(["fix: a", "feat: b", "feat!: c"])
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_leaving_zero_major_goes_to_one(self) -> None:
        commits = parse_commits(["feat!: stable API"])
        self.assertEqual(next_version("0.9.0", commits), "0.10.0")
        self.assertEqual(next_version("1.0.0", commits), "2.0.0")

    def test_v_prefix_accepted_and_malformed_rejected(self) -> None:
        self.assertEqual(next_version("v1.2.3", parse_commits(["fix: a"])), "1.2.4")
        for bad in ["1.2", "1.2.3-rc.1", "a.b.c", ""]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, parse_commits(["fix: a"]))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = parse_commits([
            "docs: readme",
            "fix: bug one",
            "feat: shiny",
            "Non conventional thing",
            "feat!: breaking feature",
        ])
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        expected = (
            "## [2.0.0] - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking feature\n"
            "\n"
            "### Features\n"
            "\n"
            "- shiny\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- Non conventional thing\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_text_listed_with_scope(self) -> None:
        commits = parse_commits(["fix(auth): new token\n\nBREAKING CHANGE: tokens expire"])
        notes = render_release_notes("2.0.0", commits)
        self.assertIn("### Breaking Changes\n\n- **auth**: tokens expire\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_scoped_entries_render_scope(self) -> None:
        notes = render_release_notes("1.1.0", parse_commits(["feat(cli): flag"]))
        self.assertIn("- **cli**: flag", notes)

    def test_each_commit_appears_once(self) -> None:
        commits = parse_commits(["feat!: a", "fix: b"])
        notes = render_release_notes("2.0.0", commits)
        self.assertEqual(notes.count("- a"), 1)
        self.assertEqual(notes.count("- b"), 1)

    def test_empty_release_has_no_sections(self) -> None:
        notes = render_release_notes("0.1.0", [])
        self.assertEqual(notes, "## [0.1.0]\n\n_No notable changes._\n")

    def test_output_is_deterministic(self) -> None:
        msgs = ["feat: a", "fix: b", "chore: c"]
        first = render_release_notes("1.0.0", parse_commits(msgs), date="2026-01-01")
        second = render_release_notes("1.0.0", parse_commits(msgs), date="2026-01-01")
        self.assertEqual(first, second)

    def test_invalid_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("not-a-version", [])


if __name__ == "__main__":
    unittest.main()
