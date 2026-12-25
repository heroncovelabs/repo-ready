import unittest

from repo_ready.changelog_builder_d25o5_008 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_parses_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(api): add export endpoint")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add export endpoint")
        self.assertFalse(commit.breaking)

    def test_type_without_scope_has_no_scope(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer_is_breaking_with_note(self) -> None:
        message = "feat: new config\n\nbody text\n\nBREAKING CHANGE: config keys renamed"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config keys renamed",))
        self.assertEqual(commit.body, "body text")

    def test_breaking_hyphen_footer_is_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output format changed",))

    def test_multiline_breaking_footer_is_joined(self) -> None:
        message = "feat: y\n\nBREAKING CHANGE: first line\nsecond line\n\nReviewed-by: me"
        commit = parse_commit(message)
        self.assertEqual(commit.breaking_notes, ("first line second line",))

    def test_non_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: z\n\nRefs: #12")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_non_conventional_message_is_not_conventional(self) -> None:
        commit = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)

    def test_non_conventional_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("misc change\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(bump_level([commit]), None)

    def test_non_conventional_does_not_bump_version(self) -> None:
        commit = parse_commit("Add feature without prefix")
        self.assertEqual(next_version("1.2.3", [commit]), "1.2.3")

    def test_empty_message_is_non_conventional(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")

    def test_crlf_line_endings_are_normalized(self) -> None:
        commit = parse_commit("fix: crlf\r\n\r\nBREAKING CHANGE: changed\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("changed",))


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_invalid_versions(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major_when_stable(self) -> None:
        commits = [parse_commit("feat!: remove v1 API")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_breaking_footer_bumps_major_when_stable(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: b")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("fix: b")]
        self.assertEqual(next_version("1.4.2", commits), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        commits = [parse_commit("fix(ui): b"), parse_commit("docs: c")]
        self.assertEqual(next_version("1.4.2", commits), "1.4.3")

    def test_no_releasable_commits_keeps_base(self) -> None:
        commits = [parse_commit("chore: tidy"), parse_commit("plain text")]
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        commits = [parse_commit("feat!: rework")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_feat_bumps_patch(self) -> None:
        commits = [parse_commit("feat(api): add thing")]
        self.assertEqual(next_version("0.4.2", commits), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        commits = [parse_commit("fix: thing")]
        self.assertEqual(next_version("0.4.2", commits), "0.4.3")

    def test_zero_x_strongest_change_wins(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("fix!: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_bump_level_reports_strongest(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(bump_level(commits), "minor")
        self.assertEqual(bump_level([parse_commit("feat!: c")]), "major")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_breaking_features_fixes_other_order(self) -> None:
        commits = [
            parse_commit("chore: tooling"),
            parse_commit("fix: first fix"),
            parse_commit("feat: a feature"),
            parse_commit("feat(core)!: breaking feature"),
            parse_commit("not conventional"),
        ]
        notes = render_release_notes("2.0.0", commits, date="2024-05-01")
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### BREAKING CHANGES\n"
            "- **core:** breaking feature\n"
            "\n"
            "### Features\n"
            "- a feature\n"
            "\n"
            "### Bug Fixes\n"
            "- first fix\n"
            "\n"
            "### Other Changes\n"
            "- tooling\n"
            "- not conventional\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_note_is_listed(self) -> None:
        commits = [parse_commit("fix(db): migrate\n\nBREAKING CHANGE: schema moved")]
        notes = render_release_notes("1.0.1", commits)
        self.assertIn("### BREAKING CHANGES\n- **db:** migrate\n  - schema moved\n", notes)
        self.assertNotIn("### Bug Fixes", notes)

    def test_output_is_deterministic_and_omits_empty_sections(self) -> None:
        commits = [parse_commit("fix: one"), parse_commit("fix: two")]
        first = render_release_notes("0.1.1", commits)
        second = render_release_notes("0.1.1", list(commits))
        self.assertEqual(first, second)
        self.assertEqual(first, "## [0.1.1]\n\n### Bug Fixes\n- one\n- two\n")
        self.assertNotIn("BREAKING", first)
        self.assertNotIn("Features", first)


if __name__ == "__main__":
    unittest.main()
