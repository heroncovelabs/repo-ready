import unittest

from repo_ready.changelog_builder_d26o7c_168 import (
    ParsedCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_description(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())

    def test_scope_is_captured(self) -> None:
        commit = parse_commit("feat(parser): add array support")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.description, "add array support")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new output format\n"
            "\n"
            "Longer explanation here.\n"
            "\n"
            "BREAKING CHANGE: the output is now JSON"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "Longer explanation here.")
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "the output is now JSON"),)
        )
        self.assertEqual(commit.breaking_description, "the output is now JSON")

    def test_breaking_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: config keys renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config keys renamed")

    def test_other_footers_do_not_mark_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nReviewed-by: Someone")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.footers, (("Reviewed-by", "Someone"),))

    def test_crlf_messages_are_accepted(self) -> None:
        commit = parse_commit("fix: one\r\n\r\nBREAKING CHANGE: two")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.description, "one")

    def test_non_conventional_messages_return_none(self) -> None:
        for message in (
            "Update readme",
            "Merge branch 'main'",
            "feat:",
            "feat: ",
            "feat(): empty scope",
            "fix scope: missing colon",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))

    def test_empty_input_raises(self) -> None:
        for message in ("", "   \n  "):
            with self.subTest(message=message), self.assertRaises(ValueError):
                parse_commit(message)

    def test_non_string_input_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_rejects_malformed_versions(self) -> None:
        for version in ("1.2", "1.2.3.4", "01.0.0", "a.b.c", "", "1.2.3-rc.1"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                parse_version(version)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(3)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_for_feat(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): b", "fix: c"]), "1.3.0")

    def test_major_for_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: gone"]), "2.0.0")

    def test_major_for_breaking_footer(self) -> None:
        message = "fix: change\n\nBREAKING CHANGE: removed flag"
        self.assertEqual(next_version("1.2.3", [message, "feat: x"]), "2.0.0")

    def test_largest_bump_wins_regardless_of_order(self) -> None:
        commits = ["fix: a", "feat: b", "refactor!: c"]
        self.assertEqual(next_version("3.4.5", commits), "4.0.0")
        self.assertEqual(next_version("3.4.5", list(reversed(commits))), "4.0.0")

    def test_non_conventional_commits_are_ignored(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update docs", "wip"]), "1.2.3")

    def test_other_types_bump_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["chore(ci): pin"]), "1.2.4")

    def test_no_commits_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        commit = ParsedCommit(
            type="feat", scope=None, description="x", breaking=False
        )
        self.assertEqual(next_version("1.0.0", [commit]), "1.1.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix!: x"]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_zero_x_breaking_and_feature_combined(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix!: b"]), "0.5.0")

    def test_leaving_zero_major_on_breaking_is_not_done(self) -> None:
        self.assertNotEqual(next_version("0.9.0", ["feat!: x"]), "1.0.0")

    def test_invalid_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_unsupported_commit_item_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            "chore: bump deps",
            "fix(core): null pointer",
            "feat(api): add endpoint",
            "refactor!: drop legacy",
            "feat: plain feature",
            "docs: typo",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- drop legacy\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add endpoint\n"
            "- plain feature\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **core:** null pointer\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
            "- typo\n"
        )
        self.assertEqual(render_release_notes(commits, "2.0.0"), expected)

    def test_breaking_footer_goes_to_breaking_section(self) -> None:
        message = "fix: change\n\nBREAKING CHANGE: removed flag"
        text = render_release_notes([message], "3.0.0")
        self.assertIn("### BREAKING CHANGES\n\n- change\n", text)
        self.assertNotIn("Bug Fixes", text)

    def test_empty_sections_are_omitted(self) -> None:
        text = render_release_notes(["fix: only fix"], "1.0.1")
        self.assertNotIn("BREAKING", text)
        self.assertNotIn("Features", text)
        self.assertNotIn("Other Changes", text)
        self.assertIn("### Bug Fixes", text)

    def test_non_conventional_commits_are_skipped(self) -> None:
        text = render_release_notes(["Update readme"], "1.0.0")
        self.assertEqual(text, "## [1.0.0]\n\n_No notable changes._\n")

    def test_unreleased_heading_when_no_version(self) -> None:
        text = render_release_notes(["feat: x"])
        self.assertTrue(text.startswith("## Unreleased\n"))

    def test_output_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes(commits, "1.0.0"),
            render_release_notes(commits, "1.0.0"),
        )

    def test_blank_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(["fix: a"], "  ")

    def test_non_string_version_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes(["fix: a"], 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
