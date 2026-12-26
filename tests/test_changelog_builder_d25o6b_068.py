import unittest

from repo_ready.changelog_builder_d25o6b_068 import (
    parse_commit,
    parse_version,
    next_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.description, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud").type, "feat")

    def test_breaking_bang_without_scope(self) -> None:
        commit = parse_commit("feat!: drop legacy api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "drop legacy api")

    def test_breaking_bang_with_scope(self) -> None:
        commit = parse_commit("refactor(core)!: rename module")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.type, "refactor")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "fix: change defaults\n\nBody text here.\n\n"
            "BREAKING CHANGE: the default port is now 8080"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "Body text here.")
        self.assertEqual(
            commit.breaking_footers, ("the default port is now 8080",)
        )

    def test_breaking_dash_footer(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING-CHANGE: config moved")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_footers, ("config moved",))

    def test_other_footers_are_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nRefs: #12\nReviewed-by: Ann")
        self.assertFalse(commit.breaking)
        self.assertEqual(
            commit.footers, (("Refs", "#12"), ("Reviewed-by", "Ann"))
        )
        self.assertEqual(commit.breaking_footers, ())

    def test_breaking_text_in_body_without_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE happened upstream")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.description, "Update the readme")
        self.assertEqual(commit.subject, "Update the readme")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_non_conventional_with_breaking_footer_is_breaking(self) -> None:
        commit = parse_commit("misc change\n\nBREAKING CHANGE: gone")
        self.assertFalse(commit.conventional)
        self.assertTrue(commit.breaking)

    def test_surrounding_newlines_are_ignored(self) -> None:
        commit = parse_commit("\nfeat: trimmed\n")
        self.assertEqual(commit.description, "trimmed")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_plain_and_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_versions_raise(self) -> None:
        for bad in ("1.2", "1.2.3.4", "01.2.3", "a.b.c", "", "1.2.3-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a", "feat: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(api): a"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix(api): a"]), "1.2.4")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: x", "chore: y", "random text"]),
            "1.2.3",
        )

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefixed_base_is_normalized(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: a"]), "0.3.0")

    def test_pre_1_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), "0.3.0")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_pre_1_no_bump_keeps_version(self) -> None:
        self.assertEqual(next_version("0.2.3", ["chore: a"]), "0.2.3")

    def test_leaving_zero_major_with_breaking_change(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: a"]), "0.10.0")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["   "])
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        messages = [
            "docs: readme",
            "fix(core): handle null",
            "feat: add x",
            "feat!: drop y",
        ]
        expected = (
            "## Unreleased\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop y\n"
            "\n"
            "### Features\n"
            "\n"
            "- add x\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **core:** handle null\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
        )
        self.assertEqual(render_release_notes(messages), expected)

    def test_version_heading(self) -> None:
        text = render_release_notes(["fix: a"], version="1.0.1")
        self.assertTrue(text.startswith("## 1.0.1\n"))

    def test_empty_sections_are_omitted(self) -> None:
        text = render_release_notes(["fix: only"])
        self.assertNotIn("Breaking Changes", text)
        self.assertNotIn("Features", text)
        self.assertNotIn("Other Changes", text)
        self.assertIn("### Bug Fixes\n\n- only\n", text)

    def test_non_conventional_goes_to_other(self) -> None:
        text = render_release_notes(["Tidy things up"])
        self.assertEqual(
            text, "## Unreleased\n\n### Other Changes\n\n- Tidy things up\n"
        )

    def test_breaking_footer_listed_under_breaking(self) -> None:
        text = render_release_notes(["fix: a\n\nBREAKING CHANGE: b"])
        self.assertIn("### Breaking Changes\n\n- a\n", text)
        self.assertNotIn("Bug Fixes", text)

    def test_empty_list_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes([]), "## Unreleased\n")

    def test_is_deterministic(self) -> None:
        messages = ["feat: a", "fix: b", "chore: c"]
        self.assertEqual(
            render_release_notes(messages), render_release_notes(messages)
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("feat: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes([""])
        with self.assertRaises(ValueError):
            render_release_notes(["fix: a"], version="  ")


if __name__ == "__main__":
    unittest.main()
