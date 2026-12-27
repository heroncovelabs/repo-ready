import unittest

from repo_ready.changelog_builder_d27o9b_056 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(parser): add footer support")
        self.assertIsNotNone(commit)
        assert commit is not None
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.description, "add footer support")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        commit = parse_commit("Fix: handle empty input")
        assert commit is not None
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)

    def test_body_and_footers_are_separated(self) -> None:
        message = "fix: trim whitespace\n\nLonger body text.\n\nReviewed-by: Ann\nRefs: #12"
        commit = parse_commit(message)
        assert commit is not None
        self.assertEqual(commit.body, "Longer body text.")
        self.assertEqual(commit.footers, (("Reviewed-by", "Ann"), ("Refs", "#12")))
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking_without_scope(self) -> None:
        commit = parse_commit("refactor!: drop legacy API")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.type, "refactor")

    def test_bang_with_scope_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: rename endpoint")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        message = (
            "feat(config): new loader\n\n"
            "BREAKING CHANGE: config files must now be YAML\n"
            "  and not TOML"
        )
        commit = parse_commit(message)
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("config files must now be YAML\nand not TOML",),
        )
        self.assertEqual(commit.footers[0][0], "BREAKING CHANGE")

    def test_breaking_change_hyphen_footer_marks_breaking(self) -> None:
        commit = parse_commit("fix: adjust output\n\nBREAKING-CHANGE: output order changed")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output order changed",))

    def test_breaking_change_word_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING CHANGE: mentioned mid-paragraph\nstill body")
        assert commit is not None
        self.assertFalse(commit.breaking)

    def test_non_conventional_message_returns_none(self) -> None:
        self.assertIsNone(parse_commit("Update the readme"))
        self.assertIsNone(parse_commit("feat add thing"))
        self.assertIsNone(parse_commit("   \n"))

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix: y"]), "1.3.0")

    def test_breaking_bumps_major_and_resets_lower_parts(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "feat: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_scoped_commits_follow_same_rules(self) -> None:
        self.assertEqual(next_version("3.4.5", ["fix(core): y"]), "3.4.6")
        self.assertEqual(next_version("3.4.5", ["feat(core): y"]), "3.5.0")

    def test_non_conventional_and_other_types_do_not_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["Update readme", "docs: typo", "chore: deps"]),
            "1.2.3",
        )

    def test_no_commits_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_invalid_base_is_rejected(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "a.b.c", ""):
            with self.subTest(base=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: x"])

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_zero_x_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_zero_x_breaking_wins_over_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a", "feat!: b"]), "0.5.0")

    def test_zero_x_without_release_commits_is_unchanged(self) -> None:
        self.assertEqual(next_version("0.4.2", ["docs: a"]), "0.4.2")

    def test_zero_x_is_not_promoted_to_one(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: x"]), "0.10.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_breaking_features_fixes_other(self) -> None:
        notes = render_release_notes(
            "2.0.0",
            [
                "chore: bump deps",
                "fix: crash on start",
                "feat: add export",
                "feat!: drop v1 endpoints",
                "Misc change without type",
            ],
        )
        expected = (
            "## 2.0.0\n\n"
            "### Breaking changes\n\n"
            "- drop v1 endpoints\n\n"
            "### Features\n\n"
            "- add export\n\n"
            "### Fixes\n\n"
            "- crash on start\n\n"
            "### Other changes\n\n"
            "- Misc change without type\n"
            "- bump deps\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_lists_note_under_breaking(self) -> None:
        notes = render_release_notes(
            "1.0.0",
            ["feat(auth): switch tokens\n\nBREAKING CHANGE: tokens expire daily"],
        )
        self.assertIn("### Breaking changes\n\n- **auth**: switch tokens\n  - tokens expire daily\n", notes)
        self.assertNotIn("### Features", notes)

    def test_scoped_entries_are_bolded(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(cli): exit code"])
        self.assertIn("- **cli**: exit code", notes)

    def test_output_is_independent_of_input_order(self) -> None:
        messages = ["fix: b", "fix: a", "feat(x): c", "feat(a): d"]
        self.assertEqual(
            render_release_notes("1.0.0", messages),
            render_release_notes("1.0.0", list(reversed(messages))),
        )

    def test_empty_release_has_only_heading(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n")

    def test_non_conventional_uses_first_line_only(self) -> None:
        notes = render_release_notes("1.0.0", ["Tidy things\n\nlong explanation"])
        self.assertIn("### Other changes\n\n- Tidy things\n", notes)
        self.assertNotIn("long explanation", notes)


if __name__ == "__main__":
    unittest.main()
