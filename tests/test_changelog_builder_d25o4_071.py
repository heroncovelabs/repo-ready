import unittest

from repo_ready.changelog_builder_d25o4_071 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertEqual(commit.body, "")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertTrue(commit.conventional)

    def test_scope_is_parsed_and_type_lowered(self) -> None:
        commit = parse_commit("Feat(api): add endpoint")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add endpoint")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.subject, "drop legacy loader")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(api): new auth flow\n"
            "\n"
            "Explains the change.\n"
            "\n"
            "BREAKING CHANGE: tokens issued before 2.0 are rejected"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "tokens issued before 2.0 are rejected",
        )
        self.assertEqual(commit.body, "Explains the change.\n\nBREAKING CHANGE: tokens issued before 2.0 are rejected")
        self.assertEqual(commit.type, "feat")

    def test_breaking_change_footer_with_hyphen(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme\n\nmore text")
        self.assertIsInstance(commit, ConventionalCommit)
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertEqual(commit.body, "more text")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): thing").conventional)

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat(x)!: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a", "feat: b\n\nBREAKING CHANGE: c"]),
            "2.0.0",
        )

    def test_non_releasable_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["random text"]), "1.2.3")

    def test_v_prefix_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "0.3.0")

    def test_pre_1_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), "0.2.4")
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_pre_1_other_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("0.2.3", ["docs: a"]), "0.2.3")

    def test_pre_1_breaking_wins_over_feature(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a", "fix!: b"]), "0.3.0")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "01.2.3", "", "1.2.3-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_non_string_base_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", "  "])

    def test_bare_string_commits_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        messages = [
            "fix(core): handle nil",
            "feat: add export",
            "feat!: drop py2",
            "docs: readme",
            "chore: bump",
        ]
        expected = (
            "## [1.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop py2\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **core:** handle nil\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- bump\n"
        )
        self.assertEqual(render_release_notes("1.0.0", messages), expected)

    def test_breaking_footer_goes_to_breaking_section_only(self) -> None:
        text = render_release_notes(
            "v0.4.1",
            ["fix: a\n\nBREAKING CHANGE: b"],
        )
        self.assertEqual(
            text,
            "## [0.4.1]\n\n### Breaking Changes\n\n- a\n",
        )

    def test_non_conventional_commits_are_other_changes(self) -> None:
        text = render_release_notes("1.0.1", ["Tidy things"])
        self.assertEqual(
            text,
            "## [1.0.1]\n\n### Other Changes\n\n- Tidy things\n",
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## [1.0.0]\n\n_No notable changes._\n",
        )

    def test_rendering_is_deterministic(self) -> None:
        messages = ["feat: b", "feat: a"]
        self.assertEqual(
            render_release_notes("1.0.0", messages),
            render_release_notes("1.0.0", list(messages)),
        )
        self.assertIn("- b\n- a", render_release_notes("1.0.0", messages))

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", ["fix: a"])

    def test_invalid_commit_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])


if __name__ == "__main__":
    unittest.main()
