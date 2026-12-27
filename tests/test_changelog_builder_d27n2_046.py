import unittest

from repo_ready.changelog_builder_d27n2_046 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    """C1: type, optional scope, breaking '!', BREAKING CHANGE footer, subject."""

    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertTrue(c.conventional)

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("feat(parser): add streaming mode")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.description, "add streaming mode")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.description, "drop v1 endpoints")

    def test_body_and_footers_are_kept_out_of_subject(self) -> None:
        c = parse_commit("feat: subject\n\nLonger body text.\n\nReviewed-by: Z")
        self.assertEqual(c.description, "subject")
        self.assertEqual(c.body, "Longer body text.\n\nReviewed-by: Z")
        self.assertFalse(c.breaking)

    def test_parse_commits_keeps_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in commits], ["fix", "feat"])
        self.assertIsInstance(commits[0], ConventionalCommit)


class TestBreakingFooters(unittest.TestCase):
    """C4: breaking footers."""

    def test_breaking_change_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: new auth\n\nBREAKING CHANGE: tokens now expire hourly")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("tokens now expire hourly",))
        self.assertEqual(c.type, "feat")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: rename\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config key renamed",))

    def test_breaking_footer_not_at_line_start_is_ignored(self) -> None:
        c = parse_commit("fix: x\n\nmentions BREAKING CHANGE: inline only")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_footer_drives_major_bump(self) -> None:
        c = parse_commit("chore: y\n\nBREAKING CHANGE: removed thing")
        self.assertEqual(next_version("1.4.2", [c]), "2.0.0")


class TestScopedCommits(unittest.TestCase):
    """C4: scoped commits."""

    def test_scope_kept_in_release_notes(self) -> None:
        notes = render_release_notes("1.1.0", ["feat(ui): dark mode"])
        self.assertIn("- **ui:** dark mode", notes)

    def test_scoped_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(core): x"]), "1.3.0")

    def test_scope_does_not_change_bump_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(core): x"]), "1.2.4")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("fix(): nothing").scope)


class TestNonConventionalCommits(unittest.TestCase):
    """C4: non-conventional commits."""

    def test_non_conventional_message_is_not_conventional(self) -> None:
        c = parse_commit("Update the readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "Update the readme")

    def test_non_conventional_does_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["misc changes"]), "1.2.3")

    def test_non_conventional_listed_under_other_changes(self) -> None:
        notes = render_release_notes("1.2.4", ["misc changes"])
        self.assertIn("### Other Changes\n\n- misc changes", notes)

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("Rewrite everything\n\nBREAKING CHANGE: no more widgets")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(next_version("1.2.3", [c]), "2.0.0")


class TestNextVersion(unittest.TestCase):
    """C2: major/minor/patch and pre-1.0 rules."""

    def test_patch_bump_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "perf: b"]), "1.2.4")

    def test_minor_bump_for_feature(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_bump_for_breaking(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])


class TestPreOneZeroVersions(unittest.TestCase):
    """C4: 0.x version bumps."""

    def test_breaking_bumps_minor_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove x"]), "0.5.0")

    def test_breaking_footer_bumps_minor_in_0x(self) -> None:
        c = parse_commit("fix: y\n\nBREAKING CHANGE: gone")
        self.assertEqual(next_version("0.4.2", [c]), "0.5.0")

    def test_feature_bumps_patch_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.4.3")

    def test_fix_bumps_patch_in_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_breaking_plus_feature_in_0x_bumps_minor_once(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat!: b"]), "0.5.0")

    def test_no_bump_in_0x_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.2", ["docs: a"]), "0.4.2")


class TestRenderReleaseNotes(unittest.TestCase):
    """C3: deterministic grouped Markdown ordering."""

    def test_sections_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: a bug",
            "feat: a feature",
            "refactor!: breaking move",
            "misc note",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Bug Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(notes.startswith("## [2.0.0] - 2026-01-02\n"))

    def test_breaking_commit_only_in_breaking_section(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: gone"])
        self.assertIn("### Breaking Changes\n\n- gone", notes)
        self.assertNotIn("### Features", notes)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Breaking Changes", notes)
        self.assertIn("### Bug Fixes\n\n- only", notes)

    def test_deterministic_for_same_input(self) -> None:
        commits = ["feat: b", "fix: a", "feat(x): c"]
        self.assertEqual(
            render_release_notes("1.1.0", commits),
            render_release_notes("1.1.0", list(commits)),
        )

    def test_heading_without_date(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", []).startswith("## [1.0.0]\n"))

    def test_invalid_date_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [], date="2026/01/02")


if __name__ == "__main__":
    unittest.main()
