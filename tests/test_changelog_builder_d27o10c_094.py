import unittest

from repo_ready.changelog_builder_d27o10c_094 import (
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased_and_body_kept(self) -> None:
        c = parse_commit("Feat: add thing\n\nLonger explanation.")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.body, "Longer explanation.")
        self.assertEqual(c.footers, ())

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("refactor!: drop legacy api")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "drop legacy api")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("feat(parser): support footers")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "support footers")

    def test_empty_scope_parses_as_empty_string(self) -> None:
        c = parse_commit("fix(): tidy")
        self.assertEqual(c.scope, "")
        self.assertEqual(c.subject, "tidy")

    def test_crlf_line_endings_are_normalized(self) -> None:
        c = parse_commit("fix: one\r\n\r\nBody line")
        self.assertEqual(c.subject, "one")
        self.assertEqual(c.body, "Body line")

    def test_breaking_change_footer_flags_breaking(self) -> None:
        msg = "feat: new auth\n\nBREAKING CHANGE: tokens are now opaque"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "tokens are now opaque")

    def test_breaking_hyphen_footer_flags_breaking(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")

    def test_breaking_footer_multiline_continuation(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first line\nsecond line\nReviewed-by: Z"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first line\nsecond line")
        self.assertIn(("Reviewed-by", "Z"), c.footers)

    def test_breaking_footer_is_not_only_in_body(self) -> None:
        c = parse_commit("fix: x\n\nThis mentions BREAKING CHANGE in prose.")
        self.assertFalse(c.breaking)

    def test_non_conventional_message_is_kept_verbatim(self) -> None:
        c = parse_commit("Merge branch 'main' into dev")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Merge branch 'main' into dev")
        self.assertFalse(c.breaking)

    def test_non_conventional_message_with_bang_text_is_not_breaking(self) -> None:
        c = parse_commit("oops! something broke")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_non_conventional_empty_message(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")


class VersionParsingTests(unittest.TestCase):
    def test_parse_version_accepts_v_prefix(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))

    def test_parse_version_rejects_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3-rc.1")


class NextVersionTests(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: a")]), "1.2.4")

    def test_minor_for_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("feat: a")]), "1.3.0")

    def test_major_for_breaking_footer(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b\n\nBREAKING CHANGE: c")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_major_for_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("feat!: x")]), "2.0.0")

    def test_highest_bump_wins(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b"), parse_commit("docs: c")]
        self.assertEqual(next_version("2.0.0", commits), "2.1.0")

    def test_no_releasable_commits_keeps_base(self) -> None:
        commits = [parse_commit("docs: a"), parse_commit("chore: b"), parse_commit("random")]
        self.assertEqual(bump_level("1.0.0", commits), "none")
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("3.4.5", []), "3.4.5")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("Update stuff"), parse_commit("WIP")]
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")

    def test_non_conventional_commit_does_not_mask_fix(self) -> None:
        commits = [parse_commit("misc changes"), parse_commit("fix: real")]
        self.assertEqual(next_version("1.0.0", commits), "1.0.1")

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat(api): x")]), "1.1.0")
        self.assertEqual(next_version("1.0.0", [parse_commit("fix(api)!: x")]), "2.0.0")

    def test_v_prefixed_base_returns_unprefixed(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("fix: a")]), "1.0.1")


class ZeroMajorRulesTests(unittest.TestCase):
    def test_breaking_footer_bumps_minor_on_0x(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE: gone")
        self.assertEqual(next_version("0.4.2", [commit]), "0.5.0")

    def test_bang_bumps_minor_on_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat!: x")]), "0.5.0")

    def test_feat_bumps_patch_on_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat: x")]), "0.4.3")

    def test_fix_bumps_patch_on_0x(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("fix: x")]), "0.4.3")

    def test_breaking_wins_over_feat_on_0x(self) -> None:
        commits = [parse_commit("feat: x"), parse_commit("refactor!: y")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_reaching_1_0_uses_major_rules(self) -> None:
        self.assertEqual(next_version("0.9.0", [parse_commit("feat!: x")]), "0.10.0")
        self.assertEqual(next_version("1.0.0", [parse_commit("feat!: x")]), "2.0.0")


class RenderReleaseNotesTests(unittest.TestCase):
    def test_sections_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            parse_commit("chore: bump deps"),
            parse_commit("fix: crash"),
            parse_commit("feat: search"),
            parse_commit("feat!: remove v1 api"),
            parse_commit("random text"),
        ]
        out = render_release_notes("2.0.0", commits)
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove v1 api\n"
            "\n"
            "### Features\n"
            "\n"
            "- search\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: bump deps\n"
            "- random text\n"
        )
        self.assertEqual(out, expected)

    def test_scope_rendered_in_bold_and_breaking_footer_text_used(self) -> None:
        commits = [parse_commit("feat(ui): new theme\n\nBREAKING CHANGE: old theme removed")]
        out = render_release_notes("1.0.0", commits)
        self.assertIn("- **ui:** old theme removed", out)
        self.assertNotIn("### Features", out)

    def test_other_scoped_type_keeps_scope_in_parentheses(self) -> None:
        out = render_release_notes("0.1.1", [parse_commit("docs(readme): fix typo")])
        self.assertIn("- docs(readme): fix typo", out)

    def test_empty_sections_are_omitted(self) -> None:
        out = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(out, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_rendering_is_deterministic(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("fix: b")]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits))

    def test_entries_keep_input_order(self) -> None:
        commits = [parse_commit("fix: second"), parse_commit("fix: first")]
        out = render_release_notes("1.0.1", commits)
        self.assertLess(out.index("second"), out.index("first"))


if __name__ == "__main__":
    unittest.main()
