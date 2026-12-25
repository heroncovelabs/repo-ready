import unittest

from repo_ready.changelog_builder_d25o3_056 import (
    parse_commit,
    next_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_feature(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = "fix: change default\n\nBody text.\n\nBREAKING CHANGE: config key renamed"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config key renamed",))
        self.assertEqual(commit.body, "Body text.\n\nBREAKING CHANGE: config key renamed")
        self.assertEqual(commit.subject, "change default")

    def test_breaking_hyphen_footer(self) -> None:
        commit = parse_commit("feat: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("removed y",))

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme\n\nmore words")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "more words")

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): thing").conventional)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_and_non_string_inputs_rejected(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)
        for bad in (None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): x", "fix: y"]), "1.3.0")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_non_conventional_and_other_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: x", "random text"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")

    def test_zero_x_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: x"]), "0.2.4")
        self.assertEqual(next_version("0.2.3", ["fix: x"]), "0.2.4")

    def test_zero_x_no_bump_for_other_types(self) -> None:
        self.assertEqual(next_version("0.2.3", ["chore: x"]), "0.2.3")

    def test_invalid_base_rejected(self) -> None:
        for bad in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: x"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: x"])  # type: ignore[arg-type]

    def test_empty_commit_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: x", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_output_is_exact(self) -> None:
        notes = render_release_notes(
            "1.0.0",
            [
                "feat(api): add x",
                "fix: y",
                "chore: z",
                "feat!: drop",
                "random",
            ],
        )
        self.assertEqual(
            notes,
            "## [1.0.0]\n\n"
            "### Breaking changes\n\n- drop\n\n"
            "### Features\n\n- **api:** add x\n\n"
            "### Fixes\n\n- y\n\n"
            "### Other changes\n\n- z\n- random\n",
        )

    def test_breaking_fix_listed_only_as_breaking(self) -> None:
        notes = render_release_notes("2.0.0", ["fix(core): y\n\nBREAKING CHANGE: z"])
        self.assertEqual(
            notes,
            "## [2.0.0]\n\n### Breaking changes\n\n- **core:** y\n",
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## [0.1.0]\n\n_No changes._\n")

    def test_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", ["fix: a"])


if __name__ == "__main__":
    unittest.main()
