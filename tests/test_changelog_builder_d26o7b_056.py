import unittest

from repo_ready.changelog_builder_d26o7b_056 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_description(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "add export")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.description, "handle empty input")

    def test_scoped_commit_renders_scope_in_notes(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(parser): handle empty input"])
        self.assertIn("- **parser:** handle empty input", notes)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "drop v1 routes")
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "feat: new auth\n\nBody text here.\n\nBREAKING CHANGE: tokens are now opaque"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "tokens are now opaque")
        self.assertEqual(c.description, "new auth")
        self.assertEqual(c.body, "Body text here.")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config keys renamed"),))

    def test_breaking_footer_multiline_continuation(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first line\nsecond line")

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        c = parse_commit("fix: x\n\nbreaking change: maybe")
        self.assertFalse(c.breaking)

    def test_other_footers_are_kept_without_breaking(self) -> None:
        msg = "fix: correct totals\n\nReviewed-by: Ana\nRefs #42"
        c = parse_commit(msg)
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Ana"), ("Refs", "42")))

    def test_crlf_messages_are_normalised(self) -> None:
        c = parse_commit("feat(ui): button\r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(c.scope, "ui")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "gone")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "Update the readme")
        self.assertFalse(c.breaking)

    def test_empty_scope_is_non_conventional(self) -> None:
        c = parse_commit("Merge: branch main")
        # "Merge" is a well-formed type token, so this still parses as type.
        self.assertTrue(c.conventional)
        c2 = parse_commit("fix(): empty scope is not a scope")
        self.assertFalse(c2.conventional)
        self.assertIsNone(c2.type)

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("Rework things\n\nBREAKING CHANGE: no more foo")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "no more foo")

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        notes = render_release_notes("1.0.1", ["Update the readme", "fix: real fix"])
        self.assertIn("### Other Changes\n\n- Update the readme", notes)
        self.assertLess(notes.index("### Bug Fixes"), notes.index("### Other Changes"))

    def test_parsed_commit_is_passed_through(self) -> None:
        c = parse_commit("feat: x")
        self.assertIs(next(iter([c])), c)
        self.assertEqual(next_version("1.0.0", [c]), "1.1.0")

    def test_bad_input_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch_on_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feat_bumps_minor_on_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix: y"]), "1.3.0")

    def test_breaking_bumps_major_on_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "feat: y"]), "2.0.0")

    def test_breaking_footer_bumps_major_on_stable(self) -> None:
        commits = ["fix: x\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_release_worthy_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Random message"]), "1.2.3")

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_in_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_malformed_base_is_rejected(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c"):
            with self.subTest(base=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: x"])

    def test_pre_1_0_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_pre_1_0_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_1_0_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_pre_1_0_breaking_outranks_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a", "feat: b", "refactor!: c"]), "0.5.0")

    def test_pre_1_0_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.2", ["chore: deps"]), "0.4.2")

    def test_zero_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.9", ["feat!: x"]), "0.1.0")

    def test_bump_level_without_base_uses_stable_rules(self) -> None:
        self.assertEqual(bump_level(["feat!: x"]), "major")
        self.assertEqual(bump_level(["feat: x"]), "minor")
        self.assertEqual(bump_level(["fix: x"]), "patch")
        self.assertIsNone(bump_level(["docs: x"]))

    def test_bump_level_with_pre_1_0_base(self) -> None:
        self.assertEqual(bump_level(["feat!: x"], base="0.9.0"), "minor")
        self.assertEqual(bump_level(["feat: x"], base="0.9.0"), "patch")

    def test_order_of_commits_does_not_change_result(self) -> None:
        a = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("1.0.0", a), next_version("1.0.0", list(reversed(a))))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            "chore: bump deps",
            "fix: close leak",
            "feat: add search",
            "feat!: remove legacy api",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        order = [
            "### Breaking Changes",
            "### Features",
            "### Bug Fixes",
            "### Other Changes",
        ]
        positions = [notes.index(h) for h in order]
        self.assertEqual(positions, sorted(positions))

    def test_heading_includes_version_and_date(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: x"], date="2026-01-02")
        self.assertTrue(notes.startswith("## [1.0.0] - 2026-01-02\n"))

    def test_heading_without_date(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: x"])
        self.assertTrue(notes.startswith("## [1.0.0]\n"))

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: x"])
        self.assertNotIn("### Features", notes)
        self.assertNotIn("### Breaking Changes", notes)
        self.assertNotIn("### Other Changes", notes)
        self.assertIn("### Bug Fixes", notes)

    def test_breaking_commit_appears_only_in_breaking_section(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: drop v1"])
        self.assertEqual(notes.count("drop v1"), 1)
        self.assertIn("### Breaking Changes\n\n- drop v1", notes)
        self.assertNotIn("### Features", notes)

    def test_breaking_footer_text_is_used_in_breaking_section(self) -> None:
        notes = render_release_notes("2.0.0", ["feat: new auth\n\nBREAKING CHANGE: tokens opaque"])
        self.assertIn("### Breaking Changes\n\n- tokens opaque", notes)

    def test_entries_are_sorted_deterministically(self) -> None:
        a = ["fix(b): zeta", "fix: alpha", "fix(a): mid"]
        self.assertEqual(
            render_release_notes("1.0.1", a),
            render_release_notes("1.0.1", list(reversed(a))),
        )
        notes = render_release_notes("1.0.1", a)
        self.assertLess(notes.index("alpha"), notes.index("**a:** mid"))
        self.assertLess(notes.index("**a:** mid"), notes.index("**b:** zeta"))

    def test_accepts_parsed_commits(self) -> None:
        notes = render_release_notes("1.1.0", [parse_commit("feat: shiny")])
        self.assertIn("- shiny", notes)

    def test_output_ends_with_single_newline(self) -> None:
        notes = render_release_notes("1.1.0", ["feat: x"])
        self.assertTrue(notes.endswith("- x\n"))
        self.assertFalse(notes.endswith("\n\n"))

    def test_parsed_commit_type_is_frozen_dataclass(self) -> None:
        c = parse_commit("feat: x")
        self.assertIsInstance(c, ParsedCommit)
        with self.assertRaises(AttributeError):
            c.type = "fix"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
