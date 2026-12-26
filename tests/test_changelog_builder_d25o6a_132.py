import unittest

from repo_ready.changelog_builder_d25o6a_132 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        c = parse_commit("feat: add login")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "add login")
        self.assertEqual(c.footers, ())

    def test_scope_is_parsed_and_lowercased(self) -> None:
        c = parse_commit("Fix(API): handle nulls")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "handle nulls")

    def test_empty_scope_becomes_none(self) -> None:
        c = parse_commit("chore(): tidy")
        self.assertTrue(c.conventional)
        self.assertIsNone(c.scope)

    def test_breaking_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertEqual(c.subject, "drop python 3.8")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "fix: change output\n\nBody text here.\n\nBREAKING CHANGE: output is now JSON"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.body, "Body text here.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "output is now JSON"),))

    def test_breaking_change_hyphen_footer_token(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(c.breaking)

    def test_other_footers_do_not_mark_breaking(self) -> None:
        c = parse_commit("fix: x\n\nReviewed-by: Ann")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Reviewed-by", "Ann"),))

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertEqual(c.type, "")
        self.assertIsNone(c.scope)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update readme")

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: gone")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_crlf_messages_are_normalised(self) -> None:
        c = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.subject, "a")

    def test_raw_is_kept(self) -> None:
        msg = "feat: x\n"
        self.assertEqual(parse_commit(msg).raw, msg)

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_versions_raise(self) -> None:
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "a.b.c", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(1)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("fix: a")]), "1.4.3")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", [parse_commit("perf: a")]), "1.4.3")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat(ui): b")]
        self.assertEqual(next_version("1.4.2", commits), "1.5.0")

    def test_breaking_bang_bumps_major(self) -> None:
        commits = [parse_commit("feat!: remove api"), parse_commit("feat: x")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: changed")]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("wip stuff"), parse_commit("docs: readme")]
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        commits = [parse_commit("feat!: remove api")]
        self.assertEqual(next_version("0.4.7", commits), "0.5.0")

    def test_zero_x_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", [parse_commit("feat: a")]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", [parse_commit("fix: a")]), "0.4.8")

    def test_zero_x_breaking_outranks_feature(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("fix!: b")]
        self.assertEqual(next_version("0.1.0", commits), "0.2.0")

    def test_one_zero_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.0.0", [parse_commit("feat!: x")]), "2.0.0"
        )

    def test_v_prefixed_base_is_normalised(self) -> None:
        self.assertEqual(next_version("v1.0.0", []), "1.0.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])

    def test_non_commit_item_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: x"])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            parse_commit("docs: readme"),
            parse_commit("fix: crash"),
            parse_commit("feat: login"),
            parse_commit("feat!: new api"),
        ]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- new api\n"
            "\n"
            "### Features\n"
            "\n"
            "- login\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_scope_is_rendered_in_bold(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix(parser): edge")])
        self.assertIn("- **parser**: edge", notes)

    def test_non_conventional_goes_to_other(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("Tidy things")])
        self.assertIn("### Other Changes\n\n- Tidy things\n", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)

    def test_entries_sorted_deterministically(self) -> None:
        a = [parse_commit("fix: b"), parse_commit("fix(z): a"), parse_commit("fix: a")]
        b = list(reversed(a))
        self.assertEqual(
            render_release_notes("1.0.1", a), render_release_notes("1.0.1", b)
        )
        self.assertIn("- a\n- b\n- **z**: a", render_release_notes("1.0.1", a))

    def test_no_commits_renders_placeholder(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n"
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("x", [])

    def test_non_commit_item_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["fix: a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
