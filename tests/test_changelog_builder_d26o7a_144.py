import unittest

from repo_ready.changelog_builder_d26o7a_144 import (
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(parser): add lexer")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "add lexer")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        commit = parse_commit("FIX: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.bang)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer_is_breaking(self) -> None:
        commit = parse_commit(
            "feat: new auth flow\n\nSome body text.\n\n"
            "BREAKING CHANGE: tokens are now opaque"
        )
        self.assertTrue(commit.breaking)
        self.assertFalse(commit.bang)
        self.assertEqual(commit.breaking_notes, ("tokens are now opaque",))
        self.assertEqual(commit.body, "Some body text.")

    def test_breaking_hyphen_footer_is_breaking(self) -> None:
        commit = parse_commit("fix: rename option\n\nBREAKING-CHANGE: --old removed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("--old removed",))

    def test_non_footer_breaking_text_is_not_breaking(self) -> None:
        commit = parse_commit("fix: thing\n\nThis mentions BREAKING CHANGE in prose.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the README\n\nlonger body")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertFalse(commit.breaking)

    def test_non_conventional_with_breaking_footer_text_is_not_breaking(self) -> None:
        commit = parse_commit("misc change\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_non_conventional_is_never_bumped(self) -> None:
        result = next_version("1.2.3", ["Random commit", "Merge branch 'x'"])
        self.assertIsNone(result.bump)
        self.assertEqual(result.version, "1.2.3")

    def test_non_conventional_is_listed_under_other(self) -> None:
        notes = render_release_notes(["Random commit"], version="1.2.4")
        self.assertIn("### Other Changes", notes)
        self.assertIn("- Random commit", notes)
        self.assertNotIn("Breaking", notes)


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        result = next_version("1.2.3", ["fix: x"])
        self.assertEqual((result.version, result.bump), ("1.2.4", "patch"))

    def test_minor_for_feat_resets_patch(self) -> None:
        result = next_version("1.2.3", ["fix: x", "feat: y"])
        self.assertEqual((result.version, result.bump), ("1.3.0", "minor"))

    def test_major_for_breaking_bang(self) -> None:
        result = next_version("1.2.3", ["feat(core)!: y", "feat: z"])
        self.assertEqual((result.version, result.bump), ("2.0.0", "major"))

    def test_major_for_breaking_footer(self) -> None:
        result = next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: gone"])
        self.assertEqual((result.version, result.bump), ("2.0.0", "major"))

    def test_other_types_do_not_bump(self) -> None:
        result = next_version("1.2.3", ["docs: x", "chore(ci): y"])
        self.assertEqual((result.version, result.bump), ("1.2.3", None))

    def test_v_prefixed_base_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.1", ["fix: a"]).version, "2.0.2")

    def test_invalid_base_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_zero_x_breaking_bumps_minor(self) -> None:
        result = next_version("0.4.2", ["feat!: drop thing"])
        self.assertEqual((result.version, result.bump), ("0.5.0", "minor"))

    def test_zero_x_breaking_footer_bumps_minor_not_major(self) -> None:
        result = next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"])
        self.assertEqual((result.version, result.bump), ("0.5.0", "minor"))

    def test_zero_x_feat_bumps_minor(self) -> None:
        result = next_version("0.4.2", ["feat: a", "fix: b"])
        self.assertEqual((result.version, result.bump), ("0.5.0", "minor"))

    def test_zero_x_fix_bumps_patch(self) -> None:
        result = next_version("0.4.2", ["fix: a"])
        self.assertEqual((result.version, result.bump), ("0.4.3", "patch"))

    def test_leaving_zero_major_with_breaking_after_1_0(self) -> None:
        result = next_version("1.0.0", ["feat!: a"])
        self.assertEqual(result.version, "2.0.0")

    def test_order_independent(self) -> None:
        a = next_version("0.4.2", ["fix: a", "feat: b", "fix: c"])
        b = next_version("0.4.2", ["fix: c", "fix: a", "feat: b"])
        self.assertEqual(a, b)


class TestRenderReleaseNotes(unittest.TestCase):
    def test_section_order_breaking_feat_fix_other(self) -> None:
        notes = render_release_notes(
            [
                "chore: tidy",
                "fix: bug",
                "feat: thing",
                "feat!: breaking thing",
            ],
            version="2.0.0",
            date="2024-01-02",
        )
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Bug Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(notes.startswith("## [2.0.0] - 2024-01-02\n"))

    def test_scoped_entry_rendered_with_bold_scope(self) -> None:
        notes = render_release_notes(["feat(parser): add lexer"], version="1.0.0")
        self.assertIn("- **parser:** add lexer", notes)

    def test_breaking_notes_listed(self) -> None:
        notes = render_release_notes(
            ["feat(api)!: new api\n\nBREAKING CHANGE: v1 removed"], version="2.0.0"
        )
        self.assertIn("### Breaking Changes", notes)
        self.assertIn("- **api:** new api", notes)
        self.assertIn("  - BREAKING CHANGE: v1 removed", notes)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes(["fix: only"], version="1.0.1")
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Breaking Changes", notes)

    def test_unreleased_heading(self) -> None:
        self.assertTrue(render_release_notes(["fix: a"]).startswith("## Unreleased\n"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        messages = ["fix(b): two", "fix(a): one", "feat: z", "feat: a", "misc"]
        self.assertEqual(
            render_release_notes(messages, version="1.0.0"),
            render_release_notes(list(reversed(messages)), version="1.0.0"),
        )

    def test_build_release_combines_version_and_notes(self) -> None:
        result, notes = build_release("0.4.2", ["feat!: x"], date="2024-05-06")
        self.assertEqual(result.version, "0.5.0")
        self.assertTrue(notes.startswith("## [0.5.0] - 2024-05-06\n"))


if __name__ == "__main__":
    unittest.main()
