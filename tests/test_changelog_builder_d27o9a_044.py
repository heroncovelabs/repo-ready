import unittest

from repo_ready.changelog_builder_d27o9a_044 import (
    ParsedCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_note)
        self.assertEqual(c.body, "")
        self.assertEqual(c.footers, ())

    def test_type_is_lowercased_and_body_and_footers_split(self) -> None:
        msg = "Feat: add export\n\nLonger body line one.\nline two.\n\nRefs: #12\nReviewed-by: Z"
        c = parse_commit(msg)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.body, "Longer body line one.\nline two.")
        self.assertEqual(c.footers, (("Refs", "#12"), ("Reviewed-by", "Z")))
        self.assertFalse(c.breaking)

    def test_header_only_message_has_no_body(self) -> None:
        c = parse_commit("docs: update readme\n")
        self.assertEqual(c.type, "docs")
        self.assertEqual(c.body, "")

    def test_blank_message_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n")

    def test_crlf_messages_parse_like_lf(self) -> None:
        c = parse_commit("fix(api): trim\r\n\r\nbody\r\n")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.body, "body")


class BreakingFooterTests(unittest.TestCase):
    def test_breaking_change_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: new auth\n\nBREAKING CHANGE: tokens are now opaque")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "tokens are now opaque")
        self.assertEqual(c.type, "feat")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "--old removed")

    def test_breaking_footer_continuation_lines_are_kept(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING CHANGE: first line\n  second line")
        self.assertEqual(c.breaking_note, "first line\nsecond line")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("refactor!: drop legacy loader")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_note)
        self.assertEqual(c.type, "refactor")

    def test_breaking_footer_in_body_text_is_not_a_footer(self) -> None:
        c = parse_commit("fix: thing\n\nThis mentions BREAKING CHANGE: in prose.")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_note)

    def test_breaking_footer_bumps_major_after_1_0(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: x\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_bang_bumps_major_after_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(core)!: gone"]), "2.0.0")


class ScopedCommitTests(unittest.TestCase):
    def test_scope_is_captured(self) -> None:
        c = parse_commit("feat(parser): support nested groups")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.description, "support nested groups")

    def test_empty_scope_becomes_none(self) -> None:
        c = parse_commit("fix(): tidy")
        self.assertIsNone(c.scope)
        self.assertEqual(c.type, "fix")

    def test_scoped_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui/menu): add item"]), "1.3.0")

    def test_scoped_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(db): close cursor"]), "1.2.4")

    def test_scoped_entry_renders_scope_prefix(self) -> None:
        notes = render_release_notes("1.3.0", ["feat(parser): nested groups"])
        self.assertIn("- **parser:** nested groups", notes)


class NonConventionalCommitTests(unittest.TestCase):
    def test_plain_message_is_not_conventional(self) -> None:
        c = parse_commit("Update the README\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update the README")
        self.assertEqual(c.raw, "Update the README\n\nmore detail")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_unknown_words_before_colon_are_not_conventional(self) -> None:
        self.assertFalse(parse_commit("Merge branch 'x': done").conventional)

    def test_non_conventional_never_bumps(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["Add feature\n\nBREAKING CHANGE: nope"]), "1.2.3"
        )
        self.assertIsNone(bump_level(["just words"]))

    def test_non_conventional_goes_to_other_changes(self) -> None:
        notes = render_release_notes("1.2.4", ["misc cleanup"])
        self.assertIn("### Other Changes", notes)
        self.assertIn("- misc cleanup", notes)

    def test_non_conventional_is_not_listed_as_breaking(self) -> None:
        notes = render_release_notes("2.0.0", ["Stuff\n\nBREAKING CHANGE: x"])
        self.assertNotIn("Breaking Changes", notes)


class ZeroMajorBumpTests(unittest.TestCase):
    def test_breaking_bumps_minor_in_0_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: remove api"]), "0.5.0")

    def test_breaking_footer_bumps_minor_in_0_x(self) -> None:
        self.assertEqual(
            next_version("0.4.7", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_feat_bumps_minor_in_0_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: add"]), "0.5.0")

    def test_fix_bumps_patch_in_0_x(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: add"]), "0.4.8")

    def test_breaking_in_0_x_never_reaches_1_0(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: x"]), "0.10.0")

    def test_breaking_bumps_major_at_1_0(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_0_x_bump_level_is_minor_for_breaking(self) -> None:
        self.assertEqual(bump_level(["feat!: x"], base_major=0), "minor")


class NextVersionTests(unittest.TestCase):
    def test_highest_level_wins(self) -> None:
        commits = ["fix: a", "feat: b", "fix: c"]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_major_outranks_minor_and_patch(self) -> None:
        commits = ["feat: b", "fix!: c", "fix: a"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")

    def test_empty_commit_list_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_prerelease_base_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2.3-rc.1", ["fix: a"])

    def test_malformed_base_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: tooling",
            "fix: a fix",
            "feat: a feature",
            "feat!: breaking feature",
        ]
        notes = render_release_notes("2.0.0", commits, date="2024-05-01")
        order = [
            notes.index("### Breaking Changes"),
            notes.index("### Features"),
            notes.index("### Fixes"),
            notes.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(notes.startswith("## [2.0.0] - 2024-05-01\n"))

    def test_breaking_commit_listed_once_under_breaking(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: gone"])
        self.assertEqual(notes.count("gone"), 1)
        self.assertNotIn("### Features", notes)

    def test_breaking_note_is_rendered(self) -> None:
        notes = render_release_notes("2.0.0", ["feat: x\n\nBREAKING CHANGE: tokens opaque"])
        self.assertIn("- x (BREAKING: tokens opaque)", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("Breaking Changes", notes)
        self.assertNotIn("Features", notes)
        self.assertIn("### Fixes", notes)

    def test_no_date_gives_plain_heading(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", []).startswith("## [1.0.0]\n"))

    def test_output_is_deterministic_and_keeps_input_order(self) -> None:
        commits = ["fix: b", "fix: a", "feat(x): c"]
        first = render_release_notes("1.1.0", commits, date="2024-01-01")
        second = render_release_notes("1.1.0", list(commits), date="2024-01-01")
        self.assertEqual(first, second)
        self.assertLess(first.index("- b"), first.index("- a"))
        self.assertTrue(first.endswith("\n"))

    def test_expected_full_document(self) -> None:
        notes = render_release_notes(
            "1.1.0",
            ["feat(api): add export", "fix: crash", "docs: readme"],
            date="2024-02-02",
        )
        expected = (
            "## [1.1.0] - 2024-02-02\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add export\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
        )
        self.assertEqual(notes, expected)


class BuildReleaseTests(unittest.TestCase):
    def test_build_release_combines_version_and_notes(self) -> None:
        version, notes = build_release("0.1.0", ["feat: a", "fix!: b"], date="2024-03-03")
        self.assertEqual(version, "0.2.0")
        self.assertTrue(notes.startswith("## [0.2.0] - 2024-03-03\n"))
        self.assertIn("### Breaking Changes", notes)


class ParsedCommitTypeTests(unittest.TestCase):
    def test_parsed_commit_is_frozen_dataclass(self) -> None:
        c = parse_commit("fix: a")
        self.assertIsInstance(c, ParsedCommit)
        with self.assertRaises(Exception):
            c.type = "feat"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
