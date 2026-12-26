import unittest

from repo_ready.changelog_builder_d26o7c_083 import (
    parse_commit,
    next_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("feat: add login")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add login")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config file moved"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config file moved")
        self.assertEqual(c.body, "Body text.\n\nBREAKING CHANGE: config file moved")

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "removed flag")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_breaking_footer_on_non_conventional_is_not_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: something")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_leading_blank_lines_are_skipped(self) -> None:
        self.assertEqual(parse_commit("\n\nfix: a").subject, "a")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_bump_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_bump_from_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_bump_from_breaking_footer(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_major_bump_from_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix!: x", "feat: y"]), "2.0.0")

    def test_no_bump_for_other_types(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["random words"]), "1.2.3")

    def test_scoped_commits_bump_by_type(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(core): a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat(core): a"]), "1.3.0")

    def test_empty_commit_list_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "0.3.0")

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: x"]), "0.3.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: x"]), "0.2.4")

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.1", ["fix!: x"]), "0.1.0")

    def test_one_zero_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_malformed_base_raises(self) -> None:
        for bad in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])

    def test_non_string_base_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_plain_string_commits_raise(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "feat: x")  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_are_ordered(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug one",
            "feat: feature one",
            "feat!: breaking one",
            "docs: readme",
        ]
        expected = (
            "## [1.1.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- breaking one\n"
            "\n"
            "### Features\n"
            "\n"
            "- feature one\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- bug one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- readme\n"
        )
        self.assertEqual(render_release_notes("1.1.0", commits), expected)

    def test_scope_is_bolded(self) -> None:
        out = render_release_notes("1.0.1", ["fix(parser): handle empty"])
        self.assertIn("- **parser**: handle empty\n", out)

    def test_non_conventional_goes_to_other(self) -> None:
        out = render_release_notes("1.0.1", ["Misc thing"])
        self.assertEqual(
            out, "## [1.0.1]\n\n### Other Changes\n\n- Misc thing\n"
        )

    def test_footer_breaking_is_listed_as_breaking(self) -> None:
        out = render_release_notes("2.0.0", ["fix: a\n\nBREAKING CHANGE: b"])
        self.assertEqual(
            out, "## [2.0.0]\n\n### Breaking Changes\n\n- a\n"
        )

    def test_empty_release(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## [1.0.0]\n\n_No changes._\n"
        )

    def test_output_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [" "])


if __name__ == "__main__":
    unittest.main()
