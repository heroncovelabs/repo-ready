import unittest

from repo_ready.changelog_builder_d27o9b_044 import (
    bump_level,
    build_release,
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

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scope_parsed(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.description, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.group, "Breaking Changes")

    def test_breaking_change_footer(self) -> None:
        c = parse_commit("feat: new config\n\nBody text.\n\nBREAKING CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config keys renamed"),))
        self.assertEqual(c.body, "Body text.")
        self.assertEqual(c.type, "feat")

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)

    def test_breaking_footer_continuation_lines(self) -> None:
        c = parse_commit("feat: y\n\nBREAKING CHANGE: first line\nsecond line")
        self.assertEqual(c.footers[0][1], "first line\nsecond line")

    def test_breaking_text_in_body_is_not_footer(self) -> None:
        c = parse_commit("feat: y\n\nBREAKING CHANGE is discussed here.")
        self.assertFalse(c.breaking)

    def test_other_footer_is_not_breaking(self) -> None:
        c = parse_commit("fix: z\n\nRefs: #123")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#123"),))

    def test_crlf_line_endings(self) -> None:
        c = parse_commit("feat(ui): menu\r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(c.scope, "ui")
        self.assertTrue(c.breaking)

    def test_non_conventional_subject(self) -> None:
        c = parse_commit("Update the readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "Update the readme")
        self.assertFalse(c.breaking)
        self.assertEqual(c.group, "Other Changes")

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: api moved")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.group, "Breaking Changes")

    def test_missing_colon_space_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)
        self.assertFalse(parse_commit("feat add thing").conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): thing").conventional)

    def test_empty_message(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")


class TestBumpRules(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), ("1.2.4", "patch"))

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: a"]), ("1.2.4", "patch"))

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), ("1.3.0", "minor"))

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a", "fix!: b"]),
            ("2.0.0", "major"),
        )

    def test_breaking_footer_bumps_major(self) -> None:
        msgs = ["fix: a\n\nBREAKING CHANGE: b"]
        self.assertEqual(next_version("1.4.2", msgs), ("2.0.0", "major"))

    def test_scoped_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(core): x"]), ("2.1.0", "minor"))

    def test_scoped_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(core)!: x"]), ("3.0.0", "major"))

    def test_chore_and_non_conventional_do_not_release(self) -> None:
        self.assertEqual(next_version("1.0.0", ["chore: deps", "Random text"]), ("1.0.0", "none"))

    def test_empty_commit_list(self) -> None:
        self.assertEqual(next_version("0.3.1", []), ("0.3.1", "none"))

    def test_v_prefixed_base_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), ("1.0.1", "patch"))

    def test_invalid_base_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(ValueError):
            next_version("1.0.0-rc1", ["fix: a"])

    def test_result_is_deterministic_regardless_of_order(self) -> None:
        a = next_version("1.0.0", ["fix: a", "feat: b", "fix!: c"])
        b = next_version("1.0.0", ["fix!: c", "fix: a", "feat: b"])
        self.assertEqual(a, b)


class TestZeroMajorRules(unittest.TestCase):
    def test_breaking_bumps_minor_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: drop x"]), ("0.5.0", "minor"))

    def test_breaking_footer_bumps_minor_pre_1_0(self) -> None:
        msgs = ["fix: a\n\nBREAKING CHANGE: b"]
        self.assertEqual(next_version("0.4.7", msgs), ("0.5.0", "minor"))

    def test_feat_bumps_patch_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: add"]), ("0.4.8", "patch"))

    def test_fix_bumps_patch_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: add"]), ("0.4.8", "patch"))

    def test_breaking_and_feat_pre_1_0_uses_minor(self) -> None:
        msgs = ["feat: a", "feat!: b"]
        self.assertEqual(next_version("0.9.0", msgs), ("0.10.0", "minor"))

    def test_bump_level_pre_1_0_vs_post_1_0(self) -> None:
        commits = [parse_commit("feat!: x")]
        self.assertEqual(bump_level(commits, "0.1.0"), "minor")
        self.assertEqual(bump_level(commits, "1.0.0"), "major")
        self.assertEqual(bump_level(commits), "major")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_group_order_breaking_features_fixes_other(self) -> None:
        msgs = [
            "chore: tidy",
            "fix: bug one",
            "feat: new thing",
            "misc note",
            "feat!: breaking feature",
        ]
        notes = render_release_notes("2.0.0", [parse_commit(m) for m in msgs], date="2024-05-01")
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking feature\n"
            "\n"
            "### Features\n"
            "\n"
            "- new thing\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- misc note\n"
        )
        self.assertEqual(notes, expected)

    def test_scope_rendered_in_bold(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix(auth): token refresh")])
        self.assertIn("- **auth**: token refresh", notes)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking Changes", notes)
        self.assertNotIn("Other Changes", notes)
        self.assertEqual(notes, "## [1.0.1]\n\n### Fixes\n\n- a\n")

    def test_no_date_heading(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", []).startswith("## [1.0.0]\n"))

    def test_breaking_commit_listed_once(self) -> None:
        notes = render_release_notes("2.0.0", [parse_commit("feat!: x")])
        self.assertEqual(notes.count("- x"), 1)
        self.assertNotIn("### Features", notes)

    def test_non_conventional_listed_verbatim(self) -> None:
        notes = render_release_notes("1.0.0", [parse_commit("Improve docs")])
        self.assertIn("- Improve docs", notes)

    def test_rendering_is_deterministic(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(render_release_notes("1.1.0", commits), render_release_notes("1.1.0", commits))


class TestBuildRelease(unittest.TestCase):
    def test_build_release_zero_x_breaking(self) -> None:
        r = build_release("0.2.0", ["feat!: remove old api", "fix: typo"], date="2024-01-02")
        self.assertEqual(r.version, "0.3.0")
        self.assertEqual(r.bump, "minor")
        self.assertTrue(r.notes.startswith("## [0.3.0] - 2024-01-02\n"))
        self.assertIn("### Breaking Changes\n\n- remove old api\n", r.notes)
        self.assertIn("### Fixes\n\n- typo\n", r.notes)


if __name__ == "__main__":
    unittest.main()
