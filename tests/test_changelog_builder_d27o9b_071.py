import unittest

from repo_ready.changelog_builder_d27o9b_071 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(api): add pagination")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "add pagination")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: handle nulls").type, "fix")

    def test_scoped_commit_keeps_scope(self) -> None:
        c = parse_commit("fix(parser): stop crash on empty input")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.type, "fix")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_no_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("docs: update readme").scope)

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.scope, "core")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix: rename option\n\nSome body text.\n\nBREAKING CHANGE: `--old` was removed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "`--old` was removed")
        self.assertEqual(c.subject, "rename option")

    def test_breaking_change_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")

    def test_breaking_footer_text_not_in_header_is_not_breaking(self) -> None:
        # "BREAKING CHANGE" only counts as a footer, not as free text in the body.
        c = parse_commit("feat: x\n\nThis is not a BREAKING CHANGE: mention")
        self.assertFalse(c.breaking)

    def test_other_footers_recorded_but_not_breaking(self) -> None:
        c = parse_commit("fix: y\n\nReviewed-by: Someone\nRefs #12")
        self.assertFalse(c.breaking)
        self.assertIn(("Reviewed-by", "Someone"), c.footers)
        self.assertIn(("Refs", "12"), c.footers)

    def test_crlf_message_parses(self) -> None:
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "b")

    def test_non_conventional_commit(self) -> None:
        c = parse_commit("Merge branch 'main' into dev")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Merge branch 'main' into dev")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_description_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_bang_without_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat! stuff").conventional)

    def test_empty_message_does_not_raise(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestBumpStable(unittest.TestCase):
    def test_breaking_footer_bumps_major(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("feat!: x")]), "2.0.0")

    def test_scoped_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("3.1.0", [parse_commit("refactor(db)!: y")]), "4.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("feat(ui): z")]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("fix: z")]), "1.4.3")

    def test_highest_bump_wins(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b"), parse_commit("fix!: c")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")
        self.assertEqual(next_version("1.4.2", commits[:2]), "1.5.0")

    def test_other_and_non_conventional_do_not_bump(self) -> None:
        commits = [parse_commit("docs: a"), parse_commit("random message")]
        self.assertIsNone(bump_level(commits, base_major=1))
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("2.0.0", []), "2.0.0")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("fix: a")]), "1.0.1")


class TestBumpPreOne(unittest.TestCase):
    def test_breaking_bumps_minor_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat!: x")]), "0.5.0")

    def test_breaking_footer_bumps_minor_in_zero_x(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_feat_bumps_minor_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat: x")]), "0.5.0")

    def test_fix_bumps_patch_in_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("fix: x")]), "0.4.3")

    def test_major_never_bumped_automatically_in_zero_x(self) -> None:
        commits = [parse_commit("feat!: a"), parse_commit("fix: b")]
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_zero_x_breaking_level_is_minor(self) -> None:
        self.assertEqual(bump_level([parse_commit("feat!: a")], base_major=0), "minor")
        self.assertEqual(bump_level([parse_commit("feat!: a")], base_major=1), "major")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", [parse_commit("fix!: a")]), "0.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_fixed_order(self) -> None:
        commits = [
            parse_commit("fix: a"),
            parse_commit("chore: b"),
            parse_commit("feat: c"),
            parse_commit("feat!: d"),
            parse_commit("Merge main"),
        ]
        out = render_release_notes("2.0.0", commits, date="2024-01-31")
        expected = (
            "## [2.0.0] - 2024-01-31\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- d\n"
            "\n"
            "### Features\n"
            "\n"
            "- c\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- a\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- b\n"
            "- Merge main\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_section_comes_before_features_even_if_listed_later(self) -> None:
        out = render_release_notes("1.0.0", [parse_commit("feat: a"), parse_commit("fix!: b")])
        self.assertLess(out.index("### Breaking changes"), out.index("### Features"))

    def test_empty_sections_omitted_and_no_date(self) -> None:
        out = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertEqual(out, "## [1.0.1]\n\n### Fixes\n\n- a\n")

    def test_scope_rendered_bold(self) -> None:
        out = render_release_notes("1.1.0", [parse_commit("feat(api): add x")])
        self.assertIn("- **api:** add x\n", out)

    def test_breaking_footer_description_included(self) -> None:
        out = render_release_notes(
            "2.0.0", [parse_commit("fix(cli): rename\n\nBREAKING CHANGE: --old removed")]
        )
        self.assertIn("### Breaking changes", out)
        self.assertIn("- **cli:** rename (--old removed)\n", out)
        self.assertNotIn("### Fixes", out)

    def test_breaking_commit_not_duplicated(self) -> None:
        out = render_release_notes("2.0.0", [parse_commit("feat!: only once")])
        self.assertEqual(out.count("only once"), 1)

    def test_non_conventional_commit_goes_to_other(self) -> None:
        out = render_release_notes("1.0.0", [parse_commit("Initial import")])
        self.assertIn("### Other changes\n\n- Initial import\n", out)

    def test_deterministic_output(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat(x): b")]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## [0.1.0]\n")


if __name__ == "__main__":
    unittest.main()
