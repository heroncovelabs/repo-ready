import unittest

from repo_ready.changelog_builder_d26o7a_168 import (
    compute_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


def _commits(*messages):
    return [parse_commit(m) for m in messages]


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self):
        c = parse_commit("feat(parser): add streaming support")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add streaming support")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_type_is_lowercased_and_scope_optional(self):
        c = parse_commit("FIX: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_body_and_footers_are_separated_from_subject(self):
        msg = "fix: thing\n\nLonger explanation\nover two lines.\n\nRefs: #12\nReviewed-by: Z"
        c = parse_commit(msg)
        self.assertEqual(c.subject, "thing")
        self.assertEqual(c.body, "Longer explanation\nover two lines.")
        self.assertEqual(c.footers, (("Refs", "#12"), ("Reviewed-by", "Z")))

    def test_crlf_messages_parse_like_lf(self):
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(c.subject, "a")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("b",))

    def test_breaking_bang_marker(self):
        c = parse_commit("refactor(core)!: drop legacy API")
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "refactor")
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_footer_with_colon(self):
        c = parse_commit("feat: new config\n\nBREAKING CHANGE: config file moved to TOML")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config file moved to TOML",))

    def test_breaking_footer_hyphen_spelling(self):
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: y is removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("y is removed",))

    def test_breaking_footer_multiline_value_is_joined(self):
        msg = "feat: x\n\nBREAKING CHANGE: first line\n  continued here\nRefs: #3"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_notes, ("first line\ncontinued here",))
        self.assertEqual(c.footers[-1], ("Refs", "#3"))

    def test_lowercase_breaking_change_token_is_not_breaking(self):
        c = parse_commit("fix: x\n\nbreaking change: not a footer token")
        self.assertFalse(c.breaking)

    def test_breaking_text_in_body_is_not_a_footer(self):
        c = parse_commit("fix: x\n\nBREAKING CHANGE: mentioned\nin a body paragraph\n\nTrailing prose.")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_non_conventional_message(self):
        c = parse_commit("Update README with install steps\n\nMore text.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update README with install steps")
        self.assertEqual(c.body, "More text.")

    def test_empty_subject_is_not_conventional(self):
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("feat: ").conventional)


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self):
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")

    def test_minor_for_feature(self):
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")

    def test_major_for_breaking_change(self):
        self.assertEqual(next_version("1.2.3", _commits("feat!: b", "fix: a")), "2.0.0")

    def test_major_for_breaking_footer(self):
        self.assertEqual(next_version("1.2.3", _commits("feat: b\n\nBREAKING CHANGE: gone")), "2.0.0")

    def test_no_release_commits_keep_version(self):
        self.assertEqual(next_version("1.2.3", _commits("docs: x", "chore: y")), "1.2.3")

    def test_empty_commit_list_keeps_version(self):
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_patch_and_perf_bump_patch(self):
        self.assertEqual(next_version("2.0.9", _commits("perf: faster")), "2.0.10")

    def test_invalid_base_version_raises(self):
        for bad in ("1.2", "1.2.3-rc1", "a.b.c", "01.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, _commits("fix: a"))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))


class TestZeroXRules(unittest.TestCase):
    def test_breaking_change_bumps_minor_before_1_0(self):
        self.assertEqual(next_version("0.4.2", _commits("feat!: drop x")), "0.5.0")

    def test_breaking_footer_bumps_minor_before_1_0(self):
        self.assertEqual(next_version("0.4.2", _commits("fix: a\n\nBREAKING CHANGE: b")), "0.5.0")

    def test_feature_bumps_patch_before_1_0(self):
        self.assertEqual(next_version("0.4.2", _commits("feat: add y")), "0.4.3")

    def test_fix_bumps_patch_before_1_0(self):
        self.assertEqual(next_version("0.4.2", _commits("fix: z")), "0.4.3")

    def test_breaking_wins_over_feature_before_1_0(self):
        self.assertEqual(next_version("0.4.2", _commits("feat: a", "feat!: b")), "0.5.0")

    def test_zero_minor_breaking_change(self):
        self.assertEqual(next_version("0.0.1", _commits("feat!: x")), "0.1.0")

    def test_1_0_is_normal_major_rules(self):
        self.assertEqual(next_version("1.0.0", _commits("feat!: x")), "2.0.0")
        self.assertEqual(next_version("1.0.0", _commits("feat: x")), "1.1.0")

    def test_compute_bump_reports_zero_x_rules(self):
        commits = _commits("feat!: x")
        self.assertEqual(compute_bump(commits, base_major=0), "minor")
        self.assertEqual(compute_bump(commits, base_major=1), "major")
        self.assertEqual(compute_bump(_commits("feat: y"), base_major=0), "patch")
        self.assertIsNone(compute_bump(_commits("chore: z")))


class TestNonConventionalCommits(unittest.TestCase):
    def test_non_conventional_commit_does_not_release(self):
        self.assertEqual(next_version("1.0.0", _commits("Fixed stuff")), "1.0.0")

    def test_non_conventional_commit_does_not_mark_breaking(self):
        self.assertIsNone(compute_bump(_commits("BREAKING CHANGE: everything")))

    def test_non_conventional_commit_lands_in_other_changes(self):
        notes = render_release_notes("1.0.1", _commits("Tidy up scripts", "fix: real fix"))
        self.assertIn("### Bug Fixes\n\n- real fix", notes)
        self.assertIn("### Other Changes\n\n- Tidy up scripts", notes)


class TestScopedCommits(unittest.TestCase):
    def test_scope_rendered_in_bold_prefix(self):
        notes = render_release_notes("1.1.0", _commits("feat(api): add endpoint"))
        self.assertIn("- **api:** add endpoint", notes)

    def test_scoped_breaking_entry_keeps_scope_and_note(self):
        notes = render_release_notes(
            "2.0.0", _commits("fix(db)!: change schema\n\nBREAKING CHANGE: column renamed")
        )
        self.assertIn("- **db:** change schema (BREAKING: column renamed)", notes)

    def test_empty_scope_is_treated_as_no_scope(self):
        c = parse_commit("fix(): empty scope")
        self.assertEqual(c.scope, "")
        notes = render_release_notes("1.0.1", [c])
        self.assertIn("- empty scope", notes)


class TestReleaseNotes(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self):
        commits = _commits(
            "chore: bump deps",
            "fix: fix one",
            "feat: feat one",
            "refactor!: breaking refactor",
            "Plain message",
            "feat: feat two",
        )
        notes = render_release_notes("2.0.0", commits, date="2024-05-01")
        expected = (
            "## [2.0.0] - 2024-05-01\n\n"
            "### BREAKING CHANGES\n\n"
            "- breaking refactor\n\n"
            "### Features\n\n"
            "- feat one\n"
            "- feat two\n\n"
            "### Bug Fixes\n\n"
            "- fix one\n\n"
            "### Other Changes\n\n"
            "- bump deps\n"
            "- Plain message\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_feature_appears_once_in_breaking_section(self):
        notes = render_release_notes("2.0.0", _commits("feat!: big"))
        self.assertEqual(notes.count("big"), 1)
        self.assertNotIn("### Features", notes)

    def test_empty_sections_are_omitted_and_no_date_heading(self):
        notes = render_release_notes("1.0.1", _commits("fix: only fix"))
        self.assertEqual(notes, "## [1.0.1]\n\n### Bug Fixes\n\n- only fix\n")

    def test_output_is_deterministic(self):
        msgs = ["feat: a", "fix(x): b", "Other", "feat!: c"]
        first = render_release_notes("1.0.0", _commits(*msgs), date="2024-01-02")
        second = render_release_notes("1.0.0", _commits(*msgs), date="2024-01-02")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
