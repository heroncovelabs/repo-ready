import unittest

from repo_ready.changelog_builder_d25o6b_196 import (
    parse_commit,
    parse_commits,
    next_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add login")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())
        self.assertEqual(commit.body, "")

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_breaking_bang_without_scope(self) -> None:
        commit = parse_commit("feat!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "drop python 3.8")

    def test_breaking_bang_with_scope(self) -> None:
        commit = parse_commit("refactor(core)!: rename api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.type, "refactor")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: bug\n\nBREAKING CHANGE: config key renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "config key renamed"),)
        )
        self.assertEqual(commit.subject, "bug")
        self.assertEqual(commit.body, "")

    def test_breaking_hyphen_footer_is_normalized(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "removed flag"),))

    def test_body_and_other_footers(self) -> None:
        message = (
            "fix(io): close handles\n"
            "\n"
            "Handles leaked on error.\n"
            "\n"
            "Reviewed-by: Ann\n"
            "Refs #42"
        )
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "Handles leaked on error.")
        self.assertEqual(
            commit.footers, (("Reviewed-by", "Ann"), ("Refs", "42"))
        )

    def test_crlf_messages_are_normalized(self) -> None:
        commit = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "b"),))

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order(self) -> None:
        parsed = parse_commits(["fix: a", "random"])
        self.assertEqual([c.conventional for c in parsed], [True, False])

    def test_parse_commits_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_minor_for_feature(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix: y"]), "1.3.0")

    def test_major_for_breaking_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x"]), "2.0.0")

    def test_major_for_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: tidy", "docs: y"]), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["just text"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix!: x"]), "0.3.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: x"]), "0.2.4")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: x"]), "0.2.4")

    def test_zero_x_no_release_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("0.2.3", ["chore: x"]), "0.2.3")

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.1", ["feat!: x"]), "0.1.0")

    def test_one_zero_zero_breaking_is_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "v1.2.3", "1.2.3-rc.1", "", "01.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: x"])

    def test_non_string_base_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: x"])  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: x", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_output_exact(self) -> None:
        messages = [
            "fix: a",
            "feat(ui): b",
            "feat!: c",
            "docs: d",
            "not conventional",
        ]
        expected = (
            "## [1.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- c\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui:** b\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- a\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- d\n"
            "- not conventional\n"
        )
        self.assertEqual(render_release_notes("1.0.0", messages), expected)

    def test_empty_groups_are_omitted(self) -> None:
        expected = "## [0.1.0]\n\n### Fixes\n\n- only fix\n"
        self.assertEqual(
            render_release_notes("0.1.0", ["fix: only fix"]), expected
        )

    def test_no_commits_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", []), "## [2.0.0]\n")

    def test_rendering_is_deterministic(self) -> None:
        messages = ["feat: a", "fix: b"]
        self.assertEqual(
            render_release_notes("1.0.0", messages),
            render_release_notes("1.0.0", messages),
        )

    def test_breaking_commit_listed_once(self) -> None:
        text = render_release_notes("2.0.0", ["feat!: x"])
        self.assertEqual(text.count("- x"), 1)
        self.assertNotIn("### Features", text)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", ["fix: x"])
        with self.assertRaises(TypeError):
            render_release_notes(1, ["fix: x"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])


if __name__ == "__main__":
    unittest.main()
