import unittest

from repo_ready.changelog_builder_d26o7b_032 import (
    build_changelog,
    determine_bump,
    next_version,
    parse_commit,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        parsed = parse_commit("feat: add export")
        self.assertTrue(parsed.conventional)
        self.assertEqual(parsed.type, "feat")
        self.assertIsNone(parsed.scope)
        self.assertEqual(parsed.subject, "add export")
        self.assertFalse(parsed.breaking)

    def test_type_is_lowercased_and_body_is_kept(self) -> None:
        parsed = parse_commit("Fix: handle empty input\n\nLonger explanation.\nSecond line.")
        self.assertEqual(parsed.type, "fix")
        self.assertEqual(parsed.body, "Longer explanation.\nSecond line.")
        self.assertEqual(parsed.footers, ())

    def test_breaking_bang_marker_without_footer(self) -> None:
        parsed = parse_commit("refactor(core)!: rename config loader")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.scope, "core")
        self.assertIsNone(parsed.breaking_description)

    def test_breaking_change_footer_marks_commit_breaking(self) -> None:
        message = "feat: new auth\n\nDetails here.\n\nBREAKING CHANGE: tokens are now opaque"
        parsed = parse_commit(message)
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_description, "tokens are now opaque")
        self.assertEqual(parsed.body, "Details here.")
        self.assertEqual(parsed.footers, (("BREAKING CHANGE", "tokens are now opaque"),))

    def test_breaking_change_hyphen_footer_and_continuation(self) -> None:
        message = "fix: parser\n\nBREAKING-CHANGE: first line\ncontinued line\nRefs: #42"
        parsed = parse_commit(message)
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_description, "first line\ncontinued line")
        self.assertEqual(parsed.footers[-1], ("Refs", "#42"))

    def test_lowercase_breaking_change_is_not_a_breaking_footer(self) -> None:
        parsed = parse_commit("fix: thing\n\nbreaking change: not really")
        self.assertFalse(parsed.breaking)
        self.assertIsNone(parsed.breaking_description)

    def test_scoped_commit_with_empty_scope_is_unscoped(self) -> None:
        parsed = parse_commit("docs(): fix typo")
        self.assertEqual(parsed.type, "docs")
        self.assertIsNone(parsed.scope)

    def test_scoped_commit_fields(self) -> None:
        parsed = parse_commit("feat(cli/output): add json mode")
        self.assertEqual(parsed.scope, "cli/output")
        self.assertEqual(parsed.type, "feat")
        self.assertEqual(parsed.subject, "add json mode")
        self.assertFalse(parsed.breaking)

    def test_non_conventional_message(self) -> None:
        parsed = parse_commit("Updated the readme\n\nmore text")
        self.assertFalse(parsed.conventional)
        self.assertIsNone(parsed.type)
        self.assertEqual(parsed.subject, "Updated the readme")
        self.assertFalse(parsed.breaking)

    def test_non_conventional_message_with_breaking_text_is_not_breaking(self) -> None:
        parsed = parse_commit("oops BREAKING CHANGE: something\n\nBREAKING CHANGE: x")
        self.assertFalse(parsed.conventional)
        self.assertFalse(parsed.breaking)

    def test_empty_message_is_non_conventional(self) -> None:
        parsed = parse_commit("")
        self.assertFalse(parsed.conventional)
        self.assertEqual(parsed.subject, "")

    def test_crlf_line_endings(self) -> None:
        parsed = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_description, "b")


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_from_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")

    def test_major_from_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_major_from_bang_marker(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(api)!: b"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "random text"]), "1.2.3")

    def test_scoped_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): button"]), "1.3.0")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertIsNone(determine_bump(["just some words"]))
        self.assertEqual(next_version("1.2.3", ["just some words"]), "1.2.3")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(ValueError):
            next_version("1.2.3-rc1", ["fix: a"])

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix!: drop old api"]), "0.3.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.3.0"
        )

    def test_zero_x_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: new"]), "0.3.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: patch"]), "0.2.4")

    def test_zero_x_breaking_and_feature_together_bump_minor_once(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["feat: a", "fix!: b", "fix: c"]), "0.3.0"
        )

    def test_zero_x_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("0.2.3", ["chore: tidy"]), "0.2.3")

    def test_zero_to_one_requires_explicit_major_rule(self) -> None:
        # Breaking changes on 0.x never jump to 1.0.0 by themselves.
        self.assertNotEqual(next_version("0.9.0", ["feat!: x"]), "1.0.0")
        self.assertEqual(next_version("0.9.0", ["feat!: x"]), "0.10.0")


class TestBuildChangelog(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug",
            "feat: shiny",
            "feat!: removed thing",
        ]
        notes = build_changelog("2.0.0", commits)
        breaking = notes.index("### Breaking Changes")
        features = notes.index("### Features")
        fixes = notes.index("### Fixes")
        other = notes.index("### Other Changes")
        self.assertLess(breaking, features)
        self.assertLess(features, fixes)
        self.assertLess(fixes, other)

    def test_breaking_commit_listed_once_under_breaking(self) -> None:
        notes = build_changelog("1.0.0", ["feat!: removed thing"])
        self.assertIn("### Breaking Changes\n\n- removed thing", notes)
        self.assertNotIn("### Features", notes)

    def test_footer_breaking_commit_listed_under_breaking(self) -> None:
        notes = build_changelog("1.0.0", ["fix: a\n\nBREAKING CHANGE: gone"])
        self.assertIn("### Breaking Changes\n\n- a", notes)
        self.assertNotIn("### Fixes", notes)

    def test_scoped_entries_render_bold_scope(self) -> None:
        notes = build_changelog("0.3.0", ["feat(cli): json output"])
        self.assertIn("- **cli**: json output", notes)

    def test_non_conventional_commit_goes_to_other_changes(self) -> None:
        notes = build_changelog("0.2.4", ["Updated readme"])
        self.assertIn("### Other Changes\n\n- Updated readme", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Fixes", notes)

    def test_output_is_independent_of_commit_order(self) -> None:
        commits = ["fix: b", "feat(a): z", "feat(a): y", "docs: q"]
        self.assertEqual(
            build_changelog("1.1.0", commits),
            build_changelog("1.1.0", list(reversed(commits))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = build_changelog("1.0.1", ["fix: only fix"])
        self.assertIn("### Fixes", notes)
        self.assertNotIn("### Breaking Changes", notes)
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Other Changes", notes)

    def test_no_commits_renders_placeholder(self) -> None:
        self.assertEqual(
            build_changelog("1.0.0", []), "## [1.0.0]\n\n_No notable changes._\n"
        )

    def test_heading_contains_version(self) -> None:
        self.assertTrue(build_changelog("3.4.5", ["fix: a"]).startswith("## [3.4.5]\n"))


if __name__ == "__main__":
    unittest.main()
