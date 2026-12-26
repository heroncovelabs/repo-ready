import unittest

from repo_ready.changelog_builder_d26o7a_008 import (
    ParsedCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertIsInstance(commit, ParsedCommit)
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add login")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scope_is_kept_verbatim(self) -> None:
        commit = parse_commit("fix(parser/core): handle tabs")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser/core")
        self.assertEqual(commit.subject, "handle tabs")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(auth): switch tokens\n"
            "\n"
            "Longer description.\n"
            "\n"
            "BREAKING CHANGE: tokens are now opaque"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("tokens are now opaque",))
        self.assertEqual(commit.body, "Longer description.")
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "tokens are now opaque"),)
        )

    def test_breaking_hyphen_footer_token(self) -> None:
        message = "fix: change default\n\nBREAKING-CHANGE: default is now off"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("default is now off",))

    def test_bang_and_footer_together(self) -> None:
        message = "feat!: rework\n\nBREAKING CHANGE: config moved"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config moved",))

    def test_other_footers_are_not_breaking(self) -> None:
        message = "fix: crash\n\nReviewed-by: Ann\nRefs: #42"
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertEqual(
            commit.footers, (("Reviewed-by", "Ann"), ("Refs", "#42"))
        )

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        message = (
            "feat: thing\n"
            "\n"
            "BREAKING CHANGE: mentioned in body\n"
            "\n"
            "Closing paragraph."
        )
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_crlf_messages_are_normalised(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(commit.subject, "a")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("b",))

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update readme\n\nMore detail here.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update readme")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.raw, "Update readme\n\nMore detail here.")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_unclosed_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(api: x").conventional)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"feat: x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_or_blank_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix: y"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "feat: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: a\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_other_types_do_not_bump(self) -> None:
        commits = ["docs: readme", "chore: deps", "Plain message"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_zero_x_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", ["fix!: x"]), "0.1.0")

    def test_accepts_generator_of_commits(self) -> None:
        commits = (m for m in ["feat: a"])
        self.assertEqual(next_version("1.0.0", commits), "1.1.0")

    def test_invalid_base_raises_value_error(self) -> None:
        for bad in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])

    def test_non_string_base_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_single_string_commits_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: x")  # type: ignore[arg-type]

    def test_empty_message_in_list_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: x", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            "fix: crash",
            "docs: typo",
            "feat(ui): button",
            "feat!: new api",
            "Misc commit",
            "fix(core): leak",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- new api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui**: button\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "- **core**: leak\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- typo\n"
            "- Misc commit\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_breaking_footer_lands_in_breaking_group_only(self) -> None:
        text = render_release_notes(
            "1.0.0", ["fix: a\n\nBREAKING CHANGE: b"]
        )
        self.assertEqual(
            text,
            "## [1.0.0]\n\n### Breaking Changes\n\n- a\n",
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []),
            "## [0.1.0]\n\n_No changes._\n",
        )

    def test_is_deterministic(self) -> None:
        commits = ["feat: a", "fix: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes(None, [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes("  ", [])

    def test_bad_commit_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", ["   "])
