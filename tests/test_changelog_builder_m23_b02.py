import unittest

from repo_ready.changelog_builder_m23_b02 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.body, "")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: spelling").type, "fix")

    def test_scope(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer(self) -> None:
        msg = (
            "refactor: rework config\n\n"
            "Body text here.\n\n"
            "BREAKING CHANGE: config keys are renamed\n"
            "and old files are rejected"
        )
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(
            c.breaking_description,
            "config keys are renamed\nand old files are rejected",
        )
        self.assertEqual(c.body.splitlines()[0], "Body text here.")

    def test_breaking_change_footer_hyphen_and_empty_text(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE:")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "")

    def test_footer_after_breaking_stops_at_next_token(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: old api gone\nReviewed-by: Z"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "old api gone")

    def test_breaking_footer_and_bang_together(self) -> None:
        c = parse_commit("feat!: y\n\nBREAKING CHANGE: z")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "z")

    def test_non_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("fix: z\n\nRefs: #12\nReviewed-by: Q")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Merge branch 'main' into dev\n\nmore text")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Merge branch 'main' into dev")
        self.assertEqual(c.body, "more text")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        c = parse_commit("feat:")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "feat:")

    def test_empty_message(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")
        self.assertEqual(c.raw, "")

    def test_raw_is_kept(self) -> None:
        msg = "fix: a\n\nbody"
        self.assertEqual(parse_commit(msg).raw, msg)

    def test_crlf_line_endings(self) -> None:
        c = parse_commit("feat(ui): Button\r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(c.subject, "Button")
        self.assertEqual(c.breaking_description, "gone")
        self.assertEqual(c.scope, "ui")
        self.assertTrue(c.breaking)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order(self) -> None:
        result = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in result], ["fix", "feat"])
        self.assertIsInstance(result[0], ConventionalCommit)


class TestNextVersion(unittest.TestCase):
    def test_no_commits_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_patch_for_other_types(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: a", "Merge x"]), "1.2.4")

    def test_minor_for_feature(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_major_for_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a", "feat: b"]), "2.0.0")

    def test_major_for_breaking_footer(self) -> None:
        commit = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [commit]), "2.0.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(
            next_version("1.2.3", [parse_commit("feat: a")]), "1.3.0"
        )

    def test_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")

    def test_zero_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_zero_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")

    def test_zero_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.0.9", ["fix: a"]), "0.0.10")

    def test_zero_breaking_resets_patch(self) -> None:
        self.assertEqual(
            next_version("0.4.9", ["fix: a", "feat!: b"]), "0.5.0"
        )

    def test_highest_bump_wins_regardless_of_order(self) -> None:
        a = next_version("1.0.0", ["feat: a", "fix: b", "feat!: c"])
        b = next_version("1.0.0", ["feat!: c", "fix: b", "feat: a"])
        self.assertEqual(a, "2.0.0")
        self.assertEqual(a, b)

    def test_invalid_base_raises(self) -> None:
        for bad in ["1.2", "1.2.3-rc.1", "a.b.c", "", "01.2.3"]:
            with self.subTest(base=bad):
                with self.assertRaises(ValueError):
                    next_version(bad, ["fix: a"])

    def test_non_string_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version(None, [])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_fixed_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: a bug",
            "feat: a feature",
            "feat!: breaking thing",
        ]
        out = render_release_notes("2.0.0", commits)
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking thing\n"
            "\n"
            "### Features\n"
            "\n"
            "- a feature\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- a bug\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_fix_listed_only_as_breaking(self) -> None:
        out = render_release_notes("1.0.0", ["fix: a\n\nBREAKING CHANGE: b"])
        self.assertIn("### Breaking Changes", out)
        self.assertNotIn("### Fixes", out)

    def test_scoped_entries_are_bold_prefixed(self) -> None:
        out = render_release_notes("1.0.0", ["feat(api): add route"])
        self.assertIn("- **api:** add route", out)

    def test_empty_sections_are_omitted(self) -> None:
        out = render_release_notes("1.0.0", ["fix: a"])
        self.assertNotIn("Breaking", out)
        self.assertNotIn("Features", out)
        self.assertNotIn("Other Changes", out)
        self.assertIn("### Fixes", out)

    def test_non_conventional_goes_to_other(self) -> None:
        out = render_release_notes("1.0.1", ["Update readme"])
        self.assertIn("### Other Changes\n\n- Update readme\n", out)

    def test_deterministic_regardless_of_input_order(self) -> None:
        commits = ["fix(b): two", "fix(a): one", "feat: z", "feat: y"]
        self.assertEqual(
            render_release_notes("1.1.0", commits),
            render_release_notes("1.1.0", list(reversed(commits))),
        )

    def test_entries_sorted_by_scope_then_subject(self) -> None:
        out = render_release_notes("1.0.0", ["fix(b): x", "fix(a): y", "fix: z"])
        fixes = out.split("### Fixes\n\n")[1]
        self.assertEqual(
            fixes.splitlines()[:3], ["- z", "- **a:** y", "- **b:** x"]
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n"
        )

    def test_output_ends_with_single_newline(self) -> None:
        out = render_release_notes("1.0.0", ["fix: a"])
        self.assertTrue(out.endswith("- a\n"))
        self.assertFalse(out.endswith("\n\n"))


if __name__ == "__main__":
    unittest.main()
