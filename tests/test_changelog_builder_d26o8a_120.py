import unittest

from repo_ready.changelog_builder_d26o8a_120 import (
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_scope_and_type_is_lowercased(self) -> None:
        c = parse_commit("Fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_breaking_marker_without_footer(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new config\n\nSome body text.\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config keys renamed",))
        self.assertEqual(c.body, "Some body text.\n\nBREAKING CHANGE: config keys renamed")

    def test_breaking_hyphen_footer_variant(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("removed flag",))

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertEqual(c.body, "more detail")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): x").conventional)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_message_raises_value_error(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_parse_commits_keeps_order_and_validates(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in commits], ["fix", "feat"])
        with self.assertRaises(TypeError):
            parse_commits("fix: a")  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "feat: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_scoped_commits_count(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(ui): button"]), "2.1.0")
        self.assertEqual(next_version("2.0.0", ["fix(core): crash"]), "2.0.1")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update docs", "chore: tidy"]), "1.2.3")

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_accepted_and_normalized(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_1_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_pre_1_breaking_outranks_feature(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x", "feat!: y"]), "0.5.0")

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat!: x"]), "0.1.0")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "", "01.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])

    def test_non_string_base_version_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        notes = render_release_notes(
            [
                "fix: crash",
                "docs: readme",
                "feat(ui): button",
                "feat!: drop legacy",
                "random message",
            ],
            version="2.0.0",
        )
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop legacy\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui**: button\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- random message\n"
        )
        self.assertEqual(notes, expected)

    def test_breaking_footer_notes_are_rendered(self) -> None:
        notes = render_release_notes(
            ["fix(core): keep: colon\n\nBREAKING CHANGE: drop python 3.8"],
            version="3.0.0",
        )
        self.assertIn("### Breaking Changes\n\n- **core**: keep: colon (BREAKING CHANGE: drop python 3.8)\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_unreleased_heading_and_empty_input(self) -> None:
        self.assertEqual(
            render_release_notes([]),
            "## Unreleased\n\n_No notable changes._\n",
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes(["fix: a"])
        self.assertEqual(notes, "## Unreleased\n\n### Fixes\n\n- a\n")

    def test_bad_version_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(["fix: a"], version="  ")
        with self.assertRaises(TypeError):
            render_release_notes(["fix: a"], version=1)  # type: ignore[arg-type]

    def test_render_is_deterministic(self) -> None:
        msgs = ["feat: b", "fix: a"]
        self.assertEqual(render_release_notes(msgs, "1.0.0"), render_release_notes(msgs, "1.0.0"))


if __name__ == "__main__":
    unittest.main()
