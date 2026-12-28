import unittest

from repo_ready.changelog_builder_d27n2_133 import (
    bump_level,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("feat(parser): add config loader")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "add config loader")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer_marks_breaking(self) -> None:
        message = (
            "feat(auth): switch to token sessions\n"
            "\n"
            "Longer explanation.\n"
            "\n"
            "BREAKING CHANGE: cookies are no longer accepted"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "cookies are no longer accepted")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "auth")

    def test_hyphenated_breaking_change_footer_marks_breaking(self) -> None:
        message = "fix: change default port\n\nBREAKING-CHANGE: default port is now 8080"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "default port is now 8080")

    def test_breaking_footer_without_bang_is_not_a_header_bang(self) -> None:
        commit = parse_commit("chore: tidy\n\nBREAKING CHANGE: removed flag --old")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "chore")

    def test_non_conventional_message_is_kept_as_other(self) -> None:
        commit = parse_commit("Merge branch 'main' into feature\n\nmore text")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Merge branch 'main' into feature")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message_with_breaking_footer_is_breaking(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: api renamed")
        self.assertFalse(commit.conventional)
        self.assertTrue(commit.breaking)

    def test_non_conventional_bang_is_not_treated_as_breaking(self) -> None:
        commit = parse_commit("feat!:missing space after colon")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_scope_is_none(self) -> None:
        commit = parse_commit("docs(): fix typo")
        self.assertTrue(commit.conventional)
        self.assertIsNone(commit.scope)

    def test_crlf_messages_are_normalized(self) -> None:
        commit = parse_commit("feat: one\r\n\r\nBREAKING CHANGE: two")
        self.assertEqual(commit.subject, "one")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "two")

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class NextVersionTests(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_for_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_major_for_breaking_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_major_for_breaking_footer(self) -> None:
        message = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [message]), "2.0.0")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "random text"]), "1.2.3")

    def test_leading_v_in_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop api"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        message = "fix: rework\n\nBREAKING CHANGE: config moved"
        self.assertEqual(next_version("0.4.2", [message]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli): new flag"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: crash"]), "0.4.3")

    def test_zero_x_breaking_wins_over_feature(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat!: b"]), "0.5.0")

    def test_bump_level_reports_pre_1_rules(self) -> None:
        commits = [parse_commit("feat!: b")]
        self.assertEqual(bump_level(commits, base_major=0), "minor")
        self.assertEqual(bump_level(commits, base_major=1), "major")

    def test_bump_level_none_for_non_conventional(self) -> None:
        self.assertIsNone(bump_level([parse_commit("just words")]))


class ReleaseNotesTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        messages = [
            "chore: bump deps",
            "fix: crash on start",
            "feat: add export",
            "feat!: remove legacy flag",
            "docs: update readme",
        ]
        notes = render_release_notes("2.0.0", [parse_commit(m) for m in messages])
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Bug Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertIn("- remove legacy flag", notes.split("### Features")[0])
        self.assertIn("- add export", notes.split("### Bug Fixes")[0].split("### Features")[1])

    def test_scoped_entries_are_rendered_with_scope(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix(parser): trim input")])
        self.assertIn("- **parser:** trim input", notes)

    def test_non_conventional_goes_to_other_changes(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("Initial import")])
        self.assertIn("### Other Changes\n\n- Initial import", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Bug Fixes", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertIn("### Bug Fixes", notes)
        self.assertNotIn("### Breaking Changes", notes)
        self.assertNotIn("### Other Changes", notes)

    def test_heading_includes_date_when_given(self) -> None:
        notes = render_release_notes("1.0.1", [], date="2026-01-02")
        self.assertTrue(notes.startswith("## [1.0.1] - 2026-01-02\n"))

    def test_rendering_is_deterministic(self) -> None:
        messages = ["feat: a", "fix: b", "feat(x)!: c", "misc"]
        first = build_release("0.9.0", messages, date="2026-01-02")
        second = build_release("0.9.0", list(messages), date="2026-01-02")
        self.assertEqual(first, second)

    def test_build_release_returns_version_and_notes(self) -> None:
        version, notes = build_release("0.4.2", ["feat(cli): new flag", "fix: crash"])
        self.assertEqual(version, "0.4.3")
        self.assertTrue(notes.startswith("## [0.4.3]\n"))
        self.assertIn("- **cli:** new flag", notes)
        self.assertIn("- crash", notes)


if __name__ == "__main__":
    unittest.main()
