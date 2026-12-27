import unittest

from repo_ready.changelog_builder_d27o10c_246 import (
    ParsedCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_parses_type_scope_and_subject(self):
        c = parse_commit("feat(parser): add token streaming")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.description, "add token streaming")
        self.assertEqual(c.subject, "feat(parser): add token streaming")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased_and_scope_optional(self):
        c = parse_commit("FIX: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)

    def test_bang_marks_breaking_without_footer(self):
        c = parse_commit("refactor!: rename config keys")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_note)

    def test_body_and_footers_are_separated_from_subject(self):
        msg = "fix: close socket\n\nLonger explanation here.\n\nReviewed-by: Ann\nRefs #42"
        c = parse_commit(msg)
        self.assertEqual(c.subject, "fix: close socket")
        self.assertEqual(c.body, "Longer explanation here.")
        self.assertIn(("Reviewed-by", "Ann"), c.footers)
        self.assertIn(("Refs", "42"), c.footers)

    def test_non_conventional_message_is_not_an_error(self):
        c = parse_commit("Update the README\n\nmore text")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.description, "Update the README")
        self.assertFalse(c.breaking)

    def test_empty_message_is_non_conventional(self):
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")


class TestBreakingFooters(unittest.TestCase):
    def test_breaking_change_footer_marks_breaking_and_keeps_note(self):
        c = parse_commit("feat: new auth\n\nBREAKING CHANGE: tokens are now opaque")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "tokens are now opaque")

    def test_breaking_hyphen_footer_is_accepted(self):
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: old flag removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "old flag removed")

    def test_breaking_footer_is_not_recognised_in_subject_position(self):
        c = parse_commit("BREAKING CHANGE: nothing here")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_breaking_footer_bumps_major_on_stable_version(self):
        self.assertEqual(next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")


class TestNextVersion(unittest.TestCase):
    def test_major_bump_resets_minor_and_patch(self):
        self.assertEqual(next_version("1.2.3", ["feat!: drop legacy"]), "2.0.0")

    def test_minor_bump_resets_patch(self):
        self.assertEqual(next_version("1.2.3", ["feat: add export", "fix: typo"]), "1.3.0")

    def test_patch_bump(self):
        self.assertEqual(next_version("1.2.3", ["fix: crash on start"]), "1.2.4")

    def test_highest_bump_wins(self):
        commits = ["fix: a", "feat: b", "fix!: c"]
        self.assertEqual(next_version("3.1.4", commits), "4.0.0")

    def test_no_releasable_commits_returns_none(self):
        self.assertIsNone(next_version("1.2.3", ["docs: readme", "chore: deps", "Plain text"]))

    def test_v_prefixed_base_is_accepted(self):
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_version_raises(self):
        with self.assertRaises(ValueError):
            parse_version("1.2")
        with self.assertRaises(ValueError):
            next_version("1.2.3-rc.1", ["fix: a"])


class TestPreOneZeroBumps(unittest.TestCase):
    def test_breaking_change_on_zero_x_bumps_minor_not_major(self):
        self.assertEqual(next_version("0.2.3", ["feat!: remove api"]), "0.3.0")

    def test_breaking_footer_on_zero_x_bumps_minor(self):
        self.assertEqual(next_version("0.9.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.10.0")

    def test_feat_on_zero_x_bumps_minor(self):
        self.assertEqual(next_version("0.2.3", ["feat: add thing"]), "0.3.0")

    def test_fix_on_zero_x_bumps_patch(self):
        self.assertEqual(next_version("0.2.3", ["fix: thing"]), "0.2.4")

    def test_zero_x_never_jumps_to_one_without_explicit_major(self):
        self.assertEqual(next_version("0.9.9", ["feat: a", "fix: b"]), "0.10.0")

    def test_same_breaking_commit_bumps_major_from_one_x(self):
        self.assertEqual(bump_level(["feat!: x"], base="1.0.0"), "major")
        self.assertEqual(bump_level(["feat!: x"], base="0.1.0"), "minor")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self):
        commits = [
            "chore: tidy",
            "fix: a bug",
            "feat: a feature",
            "refactor!: breaking one",
        ]
        notes = render_release_notes(commits, version="2.0.0", release_date="2024-05-01")
        order = [notes.index(h) for h in (
            "### Breaking Changes", "### Features", "### Fixes", "### Other Changes")]
        self.assertEqual(order, sorted(order))
        self.assertTrue(notes.startswith("## 2.0.0 - 2024-05-01\n"))

    def test_empty_sections_are_omitted(self):
        notes = render_release_notes(["fix: only a fix"], version="1.0.1")
        self.assertNotIn("Breaking Changes", notes)
        self.assertNotIn("Features", notes)
        self.assertIn("### Fixes", notes)

    def test_breaking_commit_listed_once_under_breaking(self):
        notes = render_release_notes(["feat!: gone"])
        self.assertEqual(notes.count("gone"), 1)
        self.assertIn("### Breaking Changes\n\n- gone", notes)

    def test_rendering_is_deterministic(self):
        commits = ["fix: b", "feat(x): a", "misc"]
        self.assertEqual(render_release_notes(commits, "1.0.0"),
                         render_release_notes(list(commits), "1.0.0"))

    def test_build_release_combines_version_and_notes(self):
        result = build_release("1.0.0", ["feat: new", "fix: old"], release_date="2024-01-02")
        self.assertEqual(result["bump"], "minor")
        self.assertEqual(result["version"], "1.1.0")
        self.assertTrue(result["notes"].startswith("## 1.1.0 - 2024-01-02"))

    def test_build_release_without_releasable_commits_is_empty(self):
        result = build_release("1.0.0", ["docs: x"])
        self.assertEqual(result, {"bump": None, "version": None, "notes": ""})


class TestScopedCommits(unittest.TestCase):
    def test_scope_is_shown_in_entry(self):
        notes = render_release_notes(["feat(cli): add flag"], version="0.1.0")
        self.assertIn("- **cli**: add flag", notes)

    def test_scoped_breaking_commit_keeps_scope_and_footer(self):
        notes = render_release_notes(["fix(db)!: new schema\n\nBREAKING CHANGE: migrate first"])
        self.assertIn("- **db**: new schema (BREAKING CHANGE: migrate first)", notes)

    def test_scoped_commit_bumps_like_unscoped(self):
        self.assertEqual(next_version("1.0.0", ["feat(api): x"]), "1.1.0")

    def test_empty_scope_is_treated_as_text_not_scope(self):
        c = parse_commit("fix(): thing")
        self.assertTrue(c.conventional)
        self.assertEqual(c.scope, "")


class TestNonConventionalCommits(unittest.TestCase):
    def test_non_conventional_does_not_bump(self):
        self.assertIsNone(bump_level(["Merge branch 'main'", "wip"]))

    def test_non_conventional_listed_under_other_changes(self):
        notes = render_release_notes(["Improve docs"], version="1.0.1")
        self.assertIn("### Other Changes\n\n- Improve docs", notes)

    def test_non_conventional_mixed_with_fix_only_adds_patch(self):
        self.assertEqual(next_version("1.0.0", ["random msg", "fix: real"]), "1.0.1")

    def test_parsed_commit_objects_are_accepted(self):
        c = ParsedCommit(raw="feat: x", subject="feat: x", conventional=True,
                         type="feat", description="x")
        self.assertEqual(next_version("1.0.0", [c]), "1.1.0")


if __name__ == "__main__":
    unittest.main()
