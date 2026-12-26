import unittest

from repo_ready.changelog_builder_d26o7b_008 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: add thing").type, "feat")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("feat(parser): support footers")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "support footers")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("fix(): tidy").scope)

    def test_bang_marks_breaking_with_subject_as_description(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix: change default\n\nBody text.\n\nBREAKING CHANGE: default is now strict"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "default is now strict")
        self.assertEqual(c.subject, "change default")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: config file moved")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config file moved")

    def test_multiline_breaking_footer_is_joined(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first part\nsecond line\n\nunrelated"
        self.assertEqual(
            parse_commit(msg).breaking_description, "first part second line"
        )

    def test_breaking_footer_is_case_sensitive_and_requires_colon(self) -> None:
        self.assertFalse(parse_commit("feat: x\n\nbreaking change: no").breaking)
        self.assertFalse(parse_commit("feat: x\n\nBREAKING CHANGE no colon").breaking)

    def test_crlf_messages_are_handled(self) -> None:
        c = parse_commit("feat: x\r\n\r\nBREAKING CHANGE: crlf works\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "crlf works")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nMore details.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_non_conventional_with_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: ignored")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_message_is_non_conventional(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")


class TestParseVersion(unittest.TestCase):
    def test_parses_with_and_without_v(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)


def _c(msg: str) -> ConventionalCommit:
    return parse_commit(msg)


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", [_c("fix: a")]), "1.2.4")

    def test_minor_from_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", [_c("fix: a"), _c("feat: b")]), "1.3.0")

    def test_major_from_breaking(self) -> None:
        self.assertEqual(next_version("1.2.3", [_c("feat!: b"), _c("fix: a")]), "2.0.0")

    def test_major_from_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", [_c("fix: a\n\nBREAKING CHANGE: gone")]), "2.0.0"
        )

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.2.3", [_c("feat(core): x")]), "1.3.0")
        self.assertEqual(next_version("1.2.3", [_c("fix(core): x")]), "1.2.4")

    def test_non_releasing_types_keep_version(self) -> None:
        commits = [_c("chore: tidy"), _c("docs(readme): typo"), _c("random text")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefixed_base_returns_unprefixed(self) -> None:
        self.assertEqual(next_version("v1.2.3", [_c("fix: a")]), "1.2.4")

    def test_resets_lower_components(self) -> None:
        self.assertEqual(next_version("1.2.3", [_c("feat!: x")]), "2.0.0")
        self.assertEqual(next_version("1.2.3", [_c("feat: x")]), "1.3.0")

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", [_c("feat!: x")]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", [_c("fix: x\n\nBREAKING CHANGE: y")]), "0.5.0"
        )

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", [_c("feat: x")]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [_c("fix: x")]), "0.4.3")

    def test_zero_x_breaking_never_reaches_one_automatically(self) -> None:
        self.assertEqual(next_version("0.9.9", [_c("feat!: x")]), "0.10.0")

    def test_one_point_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", [_c("feat!: x")]), "2.0.0")

    def test_non_conventional_commits_are_ignored(self) -> None:
        self.assertEqual(next_version("1.2.3", [_c("Added stuff")]), "1.2.3")
        self.assertEqual(
            next_version("0.4.2", [_c("Added stuff"), _c("fix: x")]), "0.4.3"
        )

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("not-a-version", [_c("fix: x")])

    def test_bump_level_pre_1_0_flag(self) -> None:
        commits = [_c("feat!: x")]
        self.assertEqual(bump_level(commits), "major")
        self.assertEqual(bump_level(commits, pre_1_0=True), "minor")
        self.assertIsNone(bump_level([_c("chore: x")]))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            _c("fix: a bug"),
            _c("chore: housekeeping"),
            _c("feat: a feature"),
            _c("feat!: breaking feature"),
            _c("loose message"),
        ]
        out = render_release_notes("2.0.0", commits, date="2024-01-02")
        expected = (
            "## 2.0.0 - 2024-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking feature\n"
            "\n"
            "### Features\n"
            "\n"
            "- a feature\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- a bug\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- housekeeping\n"
            "- loose message\n"
        )
        self.assertEqual(out, expected)

    def test_breaking_footer_text_is_used_and_listed_once(self) -> None:
        out = render_release_notes(
            "2.0.0", [_c("feat(api): x\n\nBREAKING CHANGE: endpoints removed")]
        )
        self.assertEqual(out.count("endpoints removed"), 1)
        self.assertNotIn("### Features", out)
        self.assertIn("### Breaking Changes\n\n- **api:** endpoints removed\n", out)

    def test_scopes_are_rendered_bold(self) -> None:
        out = render_release_notes("1.1.0", [_c("feat(parser): add x")])
        self.assertIn("- **parser:** add x", out)

    def test_empty_sections_are_omitted(self) -> None:
        out = render_release_notes("1.0.1", [_c("fix: only")])
        self.assertNotIn("Breaking", out)
        self.assertNotIn("Features", out)
        self.assertIn("### Bug Fixes", out)

    def test_heading_without_date(self) -> None:
        self.assertTrue(render_release_notes("1.0.0", [_c("fix: a")]).startswith("## 1.0.0\n"))

    def test_no_commits_renders_placeholder(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")

    def test_output_is_deterministic(self) -> None:
        commits = [_c("fix: a"), _c("feat: b")]
        self.assertEqual(
            render_release_notes("1.1.0", commits),
            render_release_notes("1.1.0", list(commits)),
        )


if __name__ == "__main__":
    unittest.main()
