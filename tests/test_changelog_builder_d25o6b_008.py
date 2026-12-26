import unittest

from repo_ready.changelog_builder_d25o6b_008 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.is_conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: Add thing").type, "feat")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("feat(parser): support scopes")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "support scopes")

    def test_body_and_footers_are_separated(self) -> None:
        msg = "fix: a bug\n\nLonger body text.\n\nReviewed-by: Ann\nRefs: #12"
        c = parse_commit(msg)
        self.assertEqual(c.body, "Longer body text.")
        self.assertEqual(c.footers, (("Reviewed-by", "Ann"), ("Refs", "#12")))

    def test_multiline_footer_continuation(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.footers, (("BREAKING CHANGE", "first line\nsecond line"),))

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nMore details here.")
        self.assertFalse(c.is_conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").is_conventional)

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestBreakingChanges(unittest.TestCase):
    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: rework config\n\nBREAKING CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("chore: tidy\n\nBREAKING-CHANGE: flags removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "flags removed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("fix: thing\n\nbreaking change: not a footer token")
        self.assertFalse(c.breaking)

    def test_breaking_footer_in_body_is_not_a_footer(self) -> None:
        # A footer must sit in the final paragraph; mid-body text is body.
        c = parse_commit("fix: thing\n\nBREAKING CHANGE: mentioned\n\nTrailing prose.")
        self.assertFalse(c.breaking)

    def test_breaking_footer_bumps_major_on_stable(self) -> None:
        msg = "fix: rework\n\nBREAKING CHANGE: removed x"
        self.assertEqual(next_version("1.4.2", [msg]), "2.0.0")

    def test_breaking_bang_bumps_major_on_stable(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: gone"]), "2.0.0")

    def test_breaking_entry_listed_first_with_description(self) -> None:
        notes = render_release_notes(
            "2.0.0",
            [
                "fix: small bug",
                "fix(core): rework\n\nBREAKING CHANGE: removed x",
            ],
        )
        self.assertIn(
            "### Breaking Changes\n\n- **core**: rework (BREAKING CHANGE: removed x)",
            notes,
        )
        self.assertLess(notes.index("Breaking Changes"), notes.index("Fixes"))


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_rejects_invalid_versions(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c", ""):
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_highest_bump_wins_regardless_of_order(self) -> None:
        commits = ["feat: b", "fix: a", "feat!: c"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")
        self.assertEqual(next_version("1.2.3", list(reversed(commits))), "2.0.0")

    def test_other_types_do_not_release(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")
        self.assertIsNone(determine_bump("1.2.3", ["docs: x"]))

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_v_prefixed_base(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove api"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("0.4.2", [msg]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: new"]), "0.4.3")

    def test_zero_x_breaking_and_feature_bump_minor_once(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat!: b"]), "0.5.0")

    def test_zero_x_bump_kind_is_reported_as_adjusted(self) -> None:
        self.assertEqual(determine_bump("0.4.2", ["feat!: b"]), "minor")
        self.assertEqual(determine_bump("0.4.2", ["feat: a"]), "patch")
        self.assertEqual(determine_bump("1.0.0", ["feat: a"]), "minor")

    def test_zero_zero_x_breaking_stays_zero_major(self) -> None:
        self.assertEqual(next_version("0.0.9", ["feat!: b"]), "0.1.0")


class TestNonConventionalCommits(unittest.TestCase):
    def test_non_conventional_does_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update stuff"]), "1.2.3")

    def test_non_conventional_listed_under_other_changes(self) -> None:
        notes = render_release_notes("1.2.4", ["fix: a", "Tweak wording"])
        self.assertIn("### Other Changes\n\n- Tweak wording", notes)


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_required_order(self) -> None:
        notes = render_release_notes(
            "2.0.0",
            [
                "chore: deps",
                "fix: bug",
                "feat: thing",
                "feat!: breaking thing",
                "docs: readme",
            ],
        )
        self.assertEqual(
            notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- breaking thing\n\n"
            "### Features\n\n- thing\n\n"
            "### Fixes\n\n- bug\n\n"
            "### Other Changes\n\n- deps\n- readme\n",
        )

    def test_scoped_entries_render_bold_scope(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(ui): button"])
        self.assertIn("- **ui**: button", notes)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)
        self.assertIn("### Fixes", notes)

    def test_no_changes_message(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_rendering_is_deterministic(self) -> None:
        msgs = ["fix(a): one", "feat: two", "misc"]
        self.assertEqual(
            render_release_notes("1.0.0", msgs),
            render_release_notes("1.0.0", list(msgs)),
        )

    def test_render_accepts_parsed_commits(self) -> None:
        c = parse_commit("feat: parsed")
        self.assertIn("- parsed", render_release_notes("0.1.0", [c]))


class TestBuildRelease(unittest.TestCase):
    def test_build_release_combines_version_and_notes(self) -> None:
        r = build_release("0.9.0", ["feat!: remove old", "fix(io): retry"])
        self.assertEqual(r.base_version, "0.9.0")
        self.assertEqual(r.bump, "minor")
        self.assertEqual(r.version, "0.10.0")
        self.assertTrue(r.notes.startswith("## 0.10.0\n"))
        self.assertIn("- **io**: retry", r.notes)


if __name__ == "__main__":
    unittest.main()
