import unittest

from repo_ready.changelog_builder_d27o9b_108 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_description(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.description, "add endpoint")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        c = parse_commit("Fix: correct typo")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "correct typo")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(core)!: drop legacy path")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ())
        self.assertEqual(c.scope, "core")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix: change default\n\nLonger body text.\n\nBREAKING CHANGE: timeout is now seconds"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("timeout is now seconds",))
        self.assertEqual(c.body, "Longer body text.")
        self.assertEqual(c.type, "fix")

    def test_breaking_hyphen_footer_is_normalised(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("removed y",))

    def test_multiline_breaking_footer_continuation(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING CHANGE: first line\nsecond line")
        self.assertEqual(c.breaking_notes, ("first line\nsecond line",))

    def test_non_breaking_footer_is_kept_but_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #42")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#42"),))

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: maybe")
        self.assertFalse(c.breaking)

    def test_non_conventional_subject(self) -> None:
        c = parse_commit("Update README and fix stuff")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.raw_subject, "Update README and fix stuff")

    def test_non_conventional_message_never_breaks(self) -> None:
        c = parse_commit("WIP stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_message(self) -> None:
        c = parse_commit("\n\n")
        self.assertFalse(c.conventional)
        self.assertEqual(c.raw_subject, "")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_non_semver(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major_after_1_0(self) -> None:
        commits = [parse_commit("feat!: drop"), parse_commit("fix: a")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_breaking_footer_bumps_major_after_1_0(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_feature_bumps_minor_after_1_0(self) -> None:
        commits = [parse_commit("feat(ui): new view"), parse_commit("fix: a")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_fix_bumps_patch_after_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: a")]), "1.2.4")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = [parse_commit("docs: readme"), parse_commit("Random commit")]
        self.assertIsNone(determine_bump(commits, "1.2.3"))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list(self) -> None:
        self.assertEqual(next_version("0.9.1", []), "0.9.1")

    def test_v_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("fix: a")]), "1.0.1")

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        commits = [parse_commit("feat!: drop api")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: changed")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        commits = [parse_commit("feat: add thing"), parse_commit("fix: a")]
        self.assertEqual(next_version("0.4.2", commits), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("fix: a")]), "0.4.3")

    def test_zero_x_breaking_and_feature_strongest_is_minor(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_no_releasable_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("chore: x")]), "0.4.2")

    def test_leaving_zero_x_with_breaking_change_goes_to_1_0(self) -> None:
        # Once the base is 1.x, the major rule applies.
        self.assertEqual(next_version("1.0.0", [parse_commit("feat!: x")]), "2.0.0")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("Did a thing"), parse_commit("BREAKING CHANGE: x")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self) -> None:
        messages = [
            "chore: tidy",
            "fix: bug one",
            "feat: feature one",
            "feat!: breaking one",
            "Non conventional line",
        ]
        notes = render_release_notes("2.0.0", [parse_commit(m) for m in messages])
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking one\n"
            "\n"
            "### Features\n"
            "\n"
            "- feature one\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- Non conventional line\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_listed_under_breaking_section(self) -> None:
        msg = "fix(db): rename column\n\nBREAKING CHANGE: column `a` is now `b`"
        notes = render_release_notes("1.0.0", [parse_commit(msg)])
        self.assertIn("### Breaking Changes\n\n- **db:** rename column\n", notes)
        self.assertIn("  - BREAKING CHANGE: column `a` is now `b`\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_multiline_breaking_note_is_single_bullet_line(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first\nsecond"
        notes = render_release_notes("1.0.0", [parse_commit(msg)])
        self.assertIn("  - BREAKING CHANGE: first second\n", notes)

    def test_scoped_entry_format(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix(parser): handle empty")])
        self.assertIn("- **parser:** handle empty\n", notes)

    def test_empty_sections_omitted_and_date_in_heading(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")], date="2024-05-01")
        self.assertEqual(notes, "## [1.0.1] - 2024-05-01\n\n### Fixes\n\n- a\n")

    def test_deterministic_for_same_input(self) -> None:
        msgs = ["feat: a", "fix: b", "docs: c"]
        first = render_release_notes("0.1.0", [parse_commit(m) for m in msgs])
        second = render_release_notes("0.1.0", [parse_commit(m) for m in msgs])
        self.assertEqual(first, second)

    def test_invalid_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("v1", [])


class TestBuildRelease(unittest.TestCase):
    def test_zero_x_build_release(self) -> None:
        release = build_release("0.4.2", ["feat!: remove old api", "fix(core): crash"])
        self.assertEqual(release.bump, "minor")
        self.assertEqual(release.version, "0.5.0")
        self.assertIn("## [0.5.0]", release.notes)
        self.assertIn("### Breaking Changes\n\n- remove old api\n", release.notes)
        self.assertIn("- **core:** crash\n", release.notes)

    def test_major_build_release(self) -> None:
        release = build_release("1.4.2", ["feat!: x"], date="2024-01-02")
        self.assertEqual(release.bump, "major")
        self.assertEqual(release.version, "2.0.0")
        self.assertTrue(release.notes.startswith("## [2.0.0] - 2024-01-02\n"))

    def test_no_release_build(self) -> None:
        release = build_release("1.4.2", ["docs: x"])
        self.assertIsNone(release.bump)
        self.assertEqual(release.version, "1.4.2")


if __name__ == "__main__":
    unittest.main()
