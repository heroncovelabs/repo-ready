import unittest

from repo_ready.changelog_builder_d25o6a_120 import (
    bump_level,
    build_release,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_and_subject_parsed(self):
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)

    def test_scope_parsed(self):
        c = parse_commit("feat(parser): add footer support")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add footer support")

    def test_bang_marks_breaking(self):
        c = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "drop v1 endpoints")

    def test_non_conventional_message_kept_as_subject(self):
        c = parse_commit("Update the readme\n\nSome body text.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update the readme")
        self.assertEqual(c.body, "Some body text.")
        self.assertFalse(c.breaking)

    def test_body_and_footers_separated(self):
        msg = "fix: a\n\nFirst body line.\n\nReviewed-by: Ann\nRefs: #12"
        c = parse_commit(msg)
        self.assertEqual(c.body, "First body line.")
        self.assertEqual(c.footers, (("REVIEWED BY", "Ann"), ("REFS", "#12")))

    def test_crlf_normalized(self):
        c = parse_commit("feat: x\r\n\r\nbody\r\n")
        self.assertEqual(c.subject, "x")
        self.assertEqual(c.body, "body")


class TestBreakingFooter(unittest.TestCase):
    def test_breaking_change_footer_marks_breaking(self):
        c = parse_commit("feat: new auth\n\nBREAKING CHANGE: tokens are now opaque")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "tokens are now opaque")
        self.assertEqual(c.type, "feat")

    def test_breaking_hyphen_footer_marks_breaking(self):
        c = parse_commit("fix: thing\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config key renamed")

    def test_multiline_breaking_footer_continuation(self):
        c = parse_commit("fix: x\n\nBREAKING CHANGE: first line\nsecond line")
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_breaking_text_in_body_is_not_a_footer(self):
        c = parse_commit("fix: x\n\nThis mentions BREAKING CHANGE: mid-line only")
        self.assertFalse(c.breaking)

    def test_breaking_footer_is_breaking_even_for_docs(self):
        c = parse_commit("docs: reword\n\nBREAKING CHANGE: anchors moved")
        self.assertTrue(c.breaking)
        self.assertEqual(bump_level([c], "1.2.3"), "major")

    def test_breaking_footer_alone_bumps_major(self):
        c = parse_commit("chore: cleanup\n\nBREAKING CHANGE: removed")
        self.assertEqual(next_version("1.2.3", [c]), "2.0.0")


class TestScopedCommits(unittest.TestCase):
    def test_scoped_commit_keeps_scope_in_notes(self):
        c = parse_commit("feat(cli): add --json flag")
        notes = render_release_notes("1.1.0", [c])
        self.assertIn("- **cli:** add --json flag", notes)

    def test_scoped_feat_still_bumps_minor(self):
        c = parse_commit("feat(cli): add --json flag")
        self.assertEqual(next_version("1.2.3", [c]), "1.3.0")

    def test_empty_scope_is_none(self):
        c = parse_commit("fix(): tidy")
        self.assertIsNone(c.scope)

    def test_scope_with_bang_and_footer(self):
        c = parse_commit("feat(core)!: rework\n\nBREAKING CHANGE: gone")
        self.assertEqual(c.scope, "core")
        self.assertTrue(c.breaking)


class TestNonConventionalCommits(unittest.TestCase):
    def test_non_conventional_does_not_bump(self):
        c = parse_commit("Add feature without prefix")
        self.assertIsNone(bump_level([c], "1.0.0"))
        self.assertEqual(next_version("1.0.0", [c]), "1.0.0")

    def test_non_conventional_with_breaking_word_not_breaking(self):
        c = parse_commit("BREAKING CHANGE: this is a plain sentence")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_non_conventional_listed_under_other_changes(self):
        c = parse_commit("Tidy up imports")
        notes = render_release_notes("1.0.1", [c])
        self.assertIn("### Other Changes\n\n- Tidy up imports", notes)
        self.assertNotIn("### Fixes", notes)

    def test_invalid_colon_format_is_non_conventional(self):
        self.assertFalse(parse_commit("feat:no space").conventional)
        self.assertFalse(parse_commit("feat(scope) missing colon").conventional)


class TestZeroXBumps(unittest.TestCase):
    def test_breaking_bumps_minor_under_0x(self):
        c = parse_commit("feat!: drop old api")
        self.assertEqual(bump_level([c], "0.4.7"), "minor")
        self.assertEqual(next_version("0.4.7", [c]), "0.5.0")

    def test_breaking_footer_bumps_minor_under_0x(self):
        c = parse_commit("fix: x\n\nBREAKING CHANGE: y")
        self.assertEqual(next_version("0.2.9", [c]), "0.3.0")

    def test_feat_bumps_patch_under_0x(self):
        c = parse_commit("feat: add thing")
        self.assertEqual(bump_level([c], "0.4.7"), "patch")
        self.assertEqual(next_version("0.4.7", [c]), "0.4.8")

    def test_fix_bumps_patch_under_0x(self):
        c = parse_commit("fix: correct thing")
        self.assertEqual(next_version("0.4.7", [c]), "0.4.8")

    def test_breaking_wins_over_feat_under_0x(self):
        commits = [parse_commit("feat: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("0.4.7", commits), "0.5.0")

    def test_one_x_major_bump_is_major(self):
        c = parse_commit("feat!: b")
        self.assertEqual(next_version("1.4.7", [c]), "2.0.0")

    def test_v_prefix_accepted(self):
        self.assertEqual(next_version("v0.4.7", [parse_commit("feat!: b")]), "0.5.0")


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch(self):
        self.assertEqual(next_version("1.2.3", [parse_commit("feat!: x")]), "2.0.0")
        self.assertEqual(next_version("1.2.3", [parse_commit("feat: x")]), "1.3.0")
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: x")]), "1.2.4")

    def test_minor_bump_resets_patch(self):
        commits = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_invalid_base_rejected(self):
        with self.assertRaises(ValueError):
            parse_version("1.2")
        with self.assertRaises(ValueError):
            next_version("1.2.3-rc1", [])

    def test_empty_commit_list_keeps_version(self):
        self.assertEqual(next_version("1.2.3", []), "1.2.3")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_section_order_breaking_feat_fix_other(self):
        commits = [
            parse_commit("chore: tooling"),
            parse_commit("fix: bug"),
            parse_commit("feat: feature"),
            parse_commit("feat!: breaking"),
        ]
        notes = render_release_notes("2.0.0", commits)
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(notes.startswith("## 2.0.0\n"))

    def test_output_independent_of_input_order(self):
        msgs = ["fix: b", "feat: z", "feat: a", "fix(x): c"]
        a = render_release_notes("1.0.0", [parse_commit(m) for m in msgs])
        b = render_release_notes("1.0.0", [parse_commit(m) for m in reversed(msgs)])
        self.assertEqual(a, b)

    def test_empty_sections_omitted(self):
        notes = render_release_notes("0.1.1", [parse_commit("fix: only")])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)
        self.assertIn("### Fixes", notes)

    def test_breaking_commit_listed_once(self):
        notes = render_release_notes("2.0.0", [parse_commit("feat!: x")])
        self.assertEqual(notes.count("x"), 1)
        self.assertNotIn("### Features", notes)

    def test_build_release_end_to_end(self):
        build = build_release("0.4.0", ["feat(ui): new view", "fix: crash", "chore: deps"])
        self.assertEqual(build.version, "0.4.1")
        self.assertEqual(build.bump, "patch")
        self.assertIn("- **ui:** new view", build.notes)


if __name__ == "__main__":
    unittest.main()
