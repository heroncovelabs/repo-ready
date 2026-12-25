import unittest

from repo_ready.changelog_builder_d25o5_132 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        c = parse_commit("feat: add thing")
        self.assertIsInstance(c, ConventionalCommit)
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add thing")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_scope_and_type_lowercased(self) -> None:
        c = parse_commit("Fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer(self) -> None:
        c = parse_commit("fix: change default\n\nbody text\n\nBREAKING CHANGE: default is now off")
        self.assertTrue(c.breaking)
        self.assertEqual(c.body, "body text\n\nBREAKING CHANGE: default is now off")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "default is now off"),))

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.footers, (("BREAKING-CHANGE", "y"),))

    def test_other_footers_are_collected_without_breaking(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #12\nReviewed-by: Z")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#12"), ("Reviewed-by", "Z")))

    def test_breaking_text_not_footer_is_ignored(self) -> None:
        c = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: mention mid-line")
        self.assertFalse(c.breaking)

    def test_crlf_and_surrounding_whitespace(self) -> None:
        c = parse_commit("\n  feat(ui):  spaced \r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(c.subject, "spaced")
        self.assertTrue(c.breaking)

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)
        self.assertEqual(c.body, "")

    def test_non_conventional_with_breaking_footer_is_not_breaking(self) -> None:
        c = parse_commit("random\n\nBREAKING CHANGE: x")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ["feat:no space", "feat(): empty scope", "feat: ", "feat!: ", ": nothing", ""]:
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_invalid_versions_raise(self) -> None:
        for bad in ["1.2", "1.2.3-rc1", "01.2.3", "a.b.c", ""]:
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_for_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_for_breaking_footer(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_major_for_bang_scoped(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(core)!: a", "feat: b"]), "2.0.0")

    def test_no_bump_for_other_types_and_non_conventional(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b", "wip"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("2.0.1", []), "2.0.1")

    def test_v_prefix_normalized(self) -> None:
        self.assertEqual(next_version("v1.0.0", []), "1.0.0")
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix: b"]), "0.5.0")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_zero_zero_breaking_goes_to_0_1_0(self) -> None:
        self.assertEqual(next_version("0.0.3", ["feat!: x"]), "0.1.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_single_string_messages_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        notes = render_release_notes(
            "2.0.0",
            [
                "chore: tidy",
                "fix: bug one",
                "feat: new thing",
                "docs: readme",
                "feat!: removed api",
                "not conventional",
            ],
        )
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- removed api\n"
            "\n"
            "### Features\n"
            "\n"
            "- new thing\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- tidy\n"
            "- readme\n"
            "- not conventional\n"
        )
        self.assertEqual(notes, expected)

    def test_scope_rendered_in_bold(self) -> None:
        notes = render_release_notes("1.0.1", ["fix(parser): edge case"])
        self.assertIn("- **parser:** edge case", notes)

    def test_breaking_footer_listed_under_breaking(self) -> None:
        notes = render_release_notes("0.5.0", ["fix: a\n\nBREAKING CHANGE: b"])
        self.assertIn("### Breaking changes\n\n- a\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Features", notes)
        self.assertNotIn("Other", notes)

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## [1.0.0]\n\n_No notable changes._\n",
        )

    def test_deterministic_output(self) -> None:
        msgs = ["feat: b", "fix: a", "chore: c"]
        self.assertEqual(render_release_notes("1.0.0", msgs), render_release_notes("1.0.0", list(msgs)))

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("nope", [])

    def test_single_string_messages_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
