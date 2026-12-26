import unittest

from repo_ready.changelog_builder_d26o7a_196 import (
    ParsedCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "add export")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_type_is_lowercased_and_body_kept(self) -> None:
        c = parse_commit("FIX: handle empty input\n\nLonger explanation\nover two lines.")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.body, "Longer explanation\nover two lines.")

    def test_crlf_line_endings_are_normalised(self) -> None:
        c = parse_commit("fix: one\r\n\r\nbody text\r\n")
        self.assertEqual(c.description, "one")
        self.assertEqual(c.body, "body text")

    def test_blank_or_non_string_message_raises(self) -> None:
        for bad in ("", "   \n  ", None, 42):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)  # type: ignore[arg-type]

    # C1 / C4: breaking footers
    def test_breaking_change_footer_marks_commit_breaking(self) -> None:
        c = parse_commit("feat: drop legacy api\n\nDetails here.\n\nBREAKING CHANGE: v1 client removed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.breaking_description, "v1 client removed")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "v1 client removed"),))
        self.assertEqual(c.body, "Details here.")

    def test_breaking_change_footer_with_hyphen_token(self) -> None:
        c = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old is gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "--old is gone")

    def test_multiline_breaking_footer_continuation(self) -> None:
        c = parse_commit(
            "refactor: reshape config\n\n"
            "BREAKING CHANGE: the config file moved\n"
            "to config/app.toml"
        )
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "the config file moved\nto config/app.toml")

    def test_breaking_footer_without_value_falls_back_to_subject(self) -> None:
        c = parse_commit("feat: new engine\n\nBREAKING CHANGE:")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "new engine")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat!: remove python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "remove python 3.8")

    def test_footer_text_inside_body_paragraph_is_not_breaking(self) -> None:
        c = parse_commit("docs: explain\nBREAKING CHANGE: not a footer, no blank line")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_other_footers_are_collected(self) -> None:
        c = parse_commit("fix: close bug\n\nReviewed-by: Z\nRefs #123")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Z"), ("Refs", "123")))

    # C1 / C4: scoped commits
    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle nested parens")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.description, "handle nested parens")

    def test_scope_with_bang_breaking(self) -> None:
        c = parse_commit("feat(api)!: switch to v2 endpoints")
        self.assertEqual(c.scope, "api")
        self.assertTrue(c.breaking)

    def test_empty_scope_is_treated_as_no_scope_in_notes(self) -> None:
        c = parse_commit("chore(): tidy")
        self.assertEqual(c.scope, "")
        self.assertEqual(render_release_notes("1.0.0", [c]).count("**"), 0)

    def test_scope_is_rendered_in_bold(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(cli): exit code"])
        self.assertIn("- **cli:** exit code", notes)

    # C1 / C4: non-conventional commits
    def test_non_conventional_message_is_not_raised(self) -> None:
        c = parse_commit("Merge branch 'main' into dev\n\nsome body")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.description, "Merge branch 'main' into dev")
        self.assertEqual(c.body, "some body")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_non_conventional_is_never_breaking_or_bumping(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update readme"]), "1.2.3")
        self.assertEqual(next_version("0.4.0", ["Update readme"]), "0.4.0")

    def test_non_conventional_goes_to_other_changes(self) -> None:
        notes = render_release_notes("1.0.0", ["Update readme"])
        self.assertIn("### Other Changes\n\n- Update readme", notes)


class TestParseVersion(unittest.TestCase):
    def test_accepts_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_rejects_prerelease_and_malformed(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    # C2: standard SemVer above 1.0.0
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: x"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_docs_and_chore_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b", "ci: c"]), "1.2.3")

    def test_empty_commit_list_returns_base(self) -> None:
        self.assertEqual(next_version("v3.1.4", []), "3.1.4")

    def test_accepts_raw_message_strings(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat: a", "fix: b"]), "1.1.0")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat(x)!: a")]
        self.assertEqual(next_version("1.0.0", commits), "2.0.0")

    def test_is_order_independent(self) -> None:
        msgs = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(next_version("1.0.0", msgs), next_version("1.0.0", list(reversed(msgs))))

    # C2 / C4: 0.x pre-1.0 rules
    def test_pre_1_0_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop thing"]), "0.5.0")

    def test_pre_1_0_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_pre_1_0_never_reaches_1_0_0_automatically(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: huge"]), "0.10.0")

    def test_pre_1_0_breaking_beats_fix_in_same_release(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a", "feat!: b"]), "0.5.0")

    def test_pre_1_0_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("0.4.2", ["docs: a"]), "0.4.2")

    def test_1_0_0_breaking_goes_to_2_0_0(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: a"]), "2.0.0")


class TestRenderReleaseNotes(unittest.TestCase):
    # C3: grouping and ordering
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            "docs: readme",
            "fix: crash",
            "feat: export",
            "refactor!: new core",
            "Initial import",
        ]
        notes = render_release_notes("2.0.0", commits, date="2026-01-05")
        expected = (
            "## [2.0.0] - 2026-01-05\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- new core\n"
            "\n"
            "### Features\n"
            "\n"
            "- export\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Initial import\n"
            "- readme\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_feat_appears_only_in_breaking_group(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: a\n\nBREAKING CHANGE: gone"])
        self.assertIn("### Breaking Changes", notes)
        self.assertNotIn("### Features", notes)

    def test_breaking_entry_uses_footer_text(self) -> None:
        notes = render_release_notes("1.0.0", ["feat(core): a\n\nBREAKING CHANGE: API renamed"])
        self.assertIn("- **core:** API renamed", notes)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only"])
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Features", notes)
        self.assertNotIn("Other", notes)

    def test_deterministic_regardless_of_input_order(self) -> None:
        commits = ["fix(b): two", "fix(a): one", "feat: z", "feat: y"]
        self.assertEqual(
            render_release_notes("1.1.0", commits),
            render_release_notes("1.1.0", list(reversed(commits))),
        )

    def test_heading_without_date_and_v_prefix_stripped(self) -> None:
        notes = render_release_notes("v0.2.0", ["fix: a"])
        self.assertTrue(notes.startswith("## [0.2.0]\n"))

    def test_accepts_parsed_commit_objects(self) -> None:
        c = parse_commit("feat: parsed")
        self.assertIsInstance(c, ParsedCommit)
        self.assertIn("- parsed", render_release_notes("0.1.0", [c]))

    def test_output_ends_with_single_newline(self) -> None:
        notes = render_release_notes("1.0.0", ["fix: a"])
        self.assertTrue(notes.endswith("- a\n"))
        self.assertFalse(notes.endswith("\n\n"))


if __name__ == "__main__":
    unittest.main()
