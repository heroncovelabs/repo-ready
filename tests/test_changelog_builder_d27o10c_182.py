import unittest

from repo_ready.changelog_builder_d27o10c_182 import (
    build_changelog,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_subject_parsed(self) -> None:
        c = parse_commit("feat(parser): add footer support")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add footer support")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased_and_subject_trimmed(self) -> None:
        c = parse_commit("FIX:   trim me   ")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "trim me")

    def test_body_and_footers_separated_from_subject(self) -> None:
        msg = "fix: handle empty input\n\nLonger body text.\n\nReviewed-by: Ann\nRefs: #12"
        c = parse_commit(msg)
        self.assertEqual(c.subject, "handle empty input")
        self.assertEqual(c.body, "Longer body text.")
        self.assertEqual(c.footers, (("Reviewed-by", "Ann"), ("Refs", "#12")))

    def test_crlf_messages_parse_like_lf(self) -> None:
        c = parse_commit("feat: x\r\n\r\nBREAKING CHANGE: y\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "y")


class TestBreakingFooters(unittest.TestCase):
    def test_breaking_change_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: new api\n\nBREAKING CHANGE: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "drop v1 endpoints")
        self.assertEqual(c.type, "feat")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "--old removed")

    def test_breaking_footer_continuation_lines_are_kept(self) -> None:
        msg = "refactor: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("chore(deps)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "deps")
        self.assertIsNone(c.breaking_description)

    def test_breaking_footer_text_mentioning_phrase_mid_body_is_not_footer(self) -> None:
        c = parse_commit("fix: thing\n\nThis is not a BREAKING CHANGE: it is prose.")
        self.assertFalse(c.breaking)

    def test_breaking_commit_drives_major_bump(self) -> None:
        self.assertEqual(
            next_version("1.4.2", ["feat: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )
        self.assertEqual(next_version("1.4.2", ["chore!: drop"]), "2.0.0")


class TestScopedCommits(unittest.TestCase):
    def test_scope_rendered_in_bold_prefix(self) -> None:
        notes = render_release_notes(["feat(api): add list endpoint"])
        self.assertIn("- **api:** add list endpoint", notes)

    def test_empty_scope_is_none(self) -> None:
        c = parse_commit("fix(): no scope really")
        self.assertIsNone(c.scope)
        self.assertTrue(c.conventional)

    def test_scoped_feature_still_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): button"]), "1.3.0")

    def test_scoped_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(ui)!: nope"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix(ui): spacing"]), "1.2.4")


class TestNonConventionalCommits(unittest.TestCase):
    def test_plain_message_is_not_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update readme")

    def test_non_conventional_does_not_bump(self) -> None:
        self.assertEqual(determine_bump(["Update readme", "wip"], "1.2.3"), "none")
        self.assertEqual(next_version("1.2.3", ["Update readme"]), "1.2.3")

    def test_non_conventional_listed_under_other_changes(self) -> None:
        notes = render_release_notes(["Update readme"])
        self.assertIn("### Other Changes", notes)
        self.assertIn("- Update readme", notes)

    def test_unknown_type_is_conventional_but_other(self) -> None:
        c = parse_commit("chore: tidy")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "chore")
        self.assertEqual(determine_bump(["chore: tidy"], "1.2.3"), "none")
        self.assertIn("### Other Changes", render_release_notes(["chore: tidy"]))

    def test_prose_with_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("this is: not conventional because of spaces").conventional)
        self.assertFalse(parse_commit("fix:nospace").conventional)


class TestZeroMajorBumps(unittest.TestCase):
    def test_breaking_bumps_minor_while_major_zero(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: y\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_feature_bumps_minor_while_major_zero(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.5.0")

    def test_fix_bumps_patch_while_major_zero(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_highest_change_wins_in_0x(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_major_one_uses_normal_rules(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: x"]), "2.0.0")
        self.assertEqual(next_version("1.4.2", ["feat: x"]), "1.5.0")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", ["fix!: x"]), "0.1.0")

    def test_no_releasable_commits_returns_base(self) -> None:
        self.assertEqual(next_version("0.4.2", ["docs: x"]), "0.4.2")


class TestVersionHelpers(unittest.TestCase):
    def test_parse_version_accepts_v_prefix(self) -> None:
        self.assertEqual(parse_version("v2.10.3"), (2, 10, 3))

    def test_parse_version_rejects_garbage(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)

    def test_next_version_rejects_invalid_base(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["feat: x"])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "docs: readme",
            "fix: crash",
            "feat: search",
            "feat!: new auth",
            "Misc change",
        ]
        notes = render_release_notes(commits, version="2.0.0", date="2024-05-01")
        order = [
            "### Breaking Changes",
            "### Features",
            "### Bug Fixes",
            "### Other Changes",
        ]
        positions = [notes.index(h) for h in order]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(notes.startswith("## 2.0.0 - 2024-05-01\n"))
        self.assertTrue(notes.endswith("\n"))

    def test_breaking_entry_uses_footer_description(self) -> None:
        notes = render_release_notes(["feat(core): x\n\nBREAKING CHANGE: config moved"])
        breaking_part = notes.split("### Features")[0]
        self.assertIn("- **core:** config moved", breaking_part)

    def test_breaking_commit_not_repeated_in_features(self) -> None:
        notes = render_release_notes(["feat!: x"])
        self.assertNotIn("### Features", notes)
        self.assertEqual(notes.count("x"), 1)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes(["fix: only"])
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Features", notes)
        self.assertIn("### Bug Fixes", notes)

    def test_output_is_independent_of_input_order(self) -> None:
        commits = ["fix: b", "feat: z", "feat: a", "fix(x): c", "misc", "feat(y): m"]
        forward = render_release_notes(commits, version="1.0.0")
        backward = render_release_notes(list(reversed(commits)), version="1.0.0")
        self.assertEqual(forward, backward)

    def test_entries_sorted_within_section(self) -> None:
        notes = render_release_notes(["feat: zeta", "feat: alpha"])
        self.assertLess(notes.index("- alpha"), notes.index("- zeta"))

    def test_build_changelog_returns_version_and_notes(self) -> None:
        version, notes = build_changelog("0.4.2", ["feat: x", "fix: y"], date="2024-01-02")
        self.assertEqual(version, "0.5.0")
        self.assertTrue(notes.startswith("## 0.5.0 - 2024-01-02\n"))
        self.assertIn("- x", notes)
        self.assertIn("- y", notes)


if __name__ == "__main__":
    unittest.main()
