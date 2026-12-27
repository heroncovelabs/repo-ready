import unittest

from repo_ready.changelog_builder_d27o9a_032 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_parses_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Fix: handle nulls").type, "fix")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor!: drop legacy api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_body_is_kept_separate_from_subject(self) -> None:
        commit = parse_commit("fix: a\n\nlonger explanation\nover two lines")
        self.assertEqual(commit.subject, "a")
        self.assertEqual(commit.body, "longer explanation\nover two lines")
        self.assertEqual(commit.footers, {})

    def test_crlf_and_surrounding_blank_lines_are_normalised(self) -> None:
        commit = parse_commit("\r\n\r\nfix: crlf\r\n\r\nbody\r\n")
        self.assertEqual(commit.subject, "crlf")
        self.assertEqual(commit.body, "body")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestBreakingFooters(unittest.TestCase):
    def test_breaking_change_footer_marks_breaking(self) -> None:
        commit = parse_commit("feat: new auth\n\nBREAKING CHANGE: tokens are now opaque")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "tokens are now opaque")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        commit = parse_commit("fix: rename\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config key renamed")

    def test_breaking_footer_is_not_treated_as_body(self) -> None:
        commit = parse_commit("feat: x\n\nsome prose\n\nBREAKING CHANGE: gone\nRefs: #7")
        self.assertEqual(commit.body, "some prose")
        self.assertEqual(commit.footers["BREAKING CHANGE"], ["gone"])
        self.assertEqual(commit.footers["Refs"], ["#7"])

    def test_footer_continuation_lines_are_appended(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING CHANGE: first line\nsecond line")
        self.assertEqual(commit.breaking_description, "first line\nsecond line")

    def test_breaking_footer_on_non_conventional_commit_is_breaking(self) -> None:
        commit = parse_commit("misc update\n\nBREAKING CHANGE: removed flag")
        self.assertFalse(commit.conventional)
        self.assertTrue(commit.breaking)

    def test_breaking_footer_forces_major_bump(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_footer_text_appears_in_breaking_section(self) -> None:
        notes = render_release_notes(
            "2.0.0", ["feat: new auth\n\nBREAKING CHANGE: tokens are opaque"]
        )
        self.assertIn("### Breaking Changes\n\n- new auth (tokens are opaque)", notes)


class TestScopedCommits(unittest.TestCase):
    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.subject, "handle empty input")

    def test_scope_with_bang_is_breaking(self) -> None:
        commit = parse_commit("feat(api)!: remove v1 endpoints")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_scope_is_bold_prefix_in_notes(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(parser): handle empty input"])
        self.assertIn("- **parser:** handle empty input", notes)

    def test_scoped_feature_still_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat(ui): dark mode"]), "1.1.0")


class TestNonConventionalCommits(unittest.TestCase):
    def test_plain_message_is_not_conventional(self) -> None:
        commit = parse_commit("Update readme")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update readme")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_non_conventional_message_does_not_raise(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")

    def test_non_conventional_commit_does_not_bump(self) -> None:
        self.assertIsNone(bump_level(["Update readme", "wip"]))
        self.assertEqual(next_version("2.3.4", ["Update readme"]), "2.3.4")

    def test_non_conventional_commit_listed_under_other_changes(self) -> None:
        notes = render_release_notes("2.3.5", ["fix: real fix", "Update readme"])
        self.assertIn("### Other Changes\n\n- Update readme", notes)

    def test_non_releasable_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("2.3.4", ["docs: x", "chore: y", "ci: z"]), "2.3.4")


class TestPreOneBumps(unittest.TestCase):
    def test_breaking_change_bumps_minor_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: drop thing"]), "0.5.0")

    def test_breaking_footer_bumps_minor_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_feature_bumps_patch_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: add thing"]), "0.4.8")

    def test_fix_bumps_patch_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: correct thing"]), "0.4.8")

    def test_highest_bump_wins_in_zero_x(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c", "docs: d"]
        self.assertEqual(next_version("0.4.7", commits), "0.5.0")

    def test_zero_x_never_jumps_to_one_automatically(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: final break"]), "0.10.0")
        self.assertNotEqual(next_version("0.9.9", ["feat!: final break"]), "1.0.0")

    def test_breaking_from_one_x_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.7", ["refactor!: x"]), "2.0.0")

    def test_zero_patch_base_bumps(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: first"]), "0.0.1")
        self.assertEqual(next_version("0.0.0", ["feat!: first"]), "0.1.0")


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "perf: b"]), "1.2.4")

    def test_minor_from_feature_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_from_breaking_resets_minor_and_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_no_releasable_commits_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat: a")]
        self.assertEqual(next_version("1.0.0", commits), "1.1.0")

    def test_invalid_base_is_rejected(self) -> None:
        for bad in ["1.2", "1.2.3-rc.1", "01.2.3", "a.b.c", ""]:
            with self.subTest(base=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "docs: readme",
            "fix: a bug",
            "feat: a feature",
            "feat!: a breaking feature",
            "Plain message",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-03-01")
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Bug Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(notes.startswith("## [2.0.0] - 2026-03-01\n"))

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Other Changes", notes)

    def test_heading_without_date(self) -> None:
        self.assertTrue(render_release_notes("1.0.1", ["fix: a"]).startswith("## [1.0.1]\n"))

    def test_output_is_deterministic(self) -> None:
        commits = ["feat(a): one", "fix: two", "chore: three"]
        self.assertEqual(
            render_release_notes("1.1.0", commits, date="2026-01-01"),
            render_release_notes("1.1.0", commits, date="2026-01-01"),
        )

    def test_each_commit_appears_once(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: x", "fix: y"])
        self.assertEqual(notes.count("- x"), 1)
        self.assertEqual(notes.count("- y"), 1)

    def test_accepts_commit_objects(self) -> None:
        commit = ConventionalCommit(
            raw="fix: z", conventional=True, type="fix", scope=None, subject="z"
        )
        self.assertIn("- z", render_release_notes("1.0.1", [commit]))


if __name__ == "__main__":
    unittest.main()
