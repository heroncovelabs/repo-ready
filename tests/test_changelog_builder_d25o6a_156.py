import unittest

from repo_ready.changelog_builder_d25o6a_156 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_breaking_bang_marker(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.subject, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explains the change.\n"
            "\n"
            "BREAKING CHANGE: config keys were renamed"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config keys were renamed")
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "config keys were renamed"),)
        )
        self.assertEqual(commit.body, "Explains the change.\n\nBREAKING CHANGE: config keys were renamed")

    def test_breaking_change_footer_with_hyphen_token(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_breaking_footer_is_case_sensitive_token(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: y")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_multiline_footer_value_is_joined(self) -> None:
        commit = parse_commit(
            "feat: x\n\nBREAKING CHANGE: first line\n  second line"
        )
        self.assertEqual(commit.breaking_description, "first line\nsecond line")

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update README")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): x").conventional)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"feat: x", 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_or_blank_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_from_feature(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_from_breaking_footer(self) -> None:
        msg = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_major_from_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore(core)!: x", "feat: y"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Random message"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat!: remove api"]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: y"
        self.assertEqual(next_version("0.4.7", [msg]), "0.5.0")

    def test_zero_x_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: a", "fix: b"]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.7", ["fix: a"]), "0.4.8")

    def test_one_zero_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_zero_zero_patch_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", ["fix!: x"]), "0.1.0")

    def test_order_of_commits_does_not_matter(self) -> None:
        a = ["fix: a", "feat: b", "fix!: c"]
        self.assertEqual(next_version("1.0.0", a), next_version("1.0.0", list(reversed(a))))

    def test_malformed_base_raises_value_error(self) -> None:
        for bad in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_bad_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["   "])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered(self) -> None:
        commits = [
            "fix: crash on start",
            "random chore",
            "feat: add search",
            "feat!: drop legacy api",
        ]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- drop legacy api\n"
            "\n"
            "### Features\n"
            "\n"
            "- add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- random chore\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_scope_is_bolded(self) -> None:
        text = render_release_notes("1.0.1", ["fix(ui): button color"])
        self.assertIn("- **ui**: button color", text)

    def test_breaking_footer_commit_listed_once_under_breaking(self) -> None:
        text = render_release_notes(
            "2.0.0", ["feat: new thing\n\nBREAKING CHANGE: old removed"]
        )
        self.assertEqual(text.count("new thing"), 1)
        self.assertIn("### BREAKING CHANGES\n\n- new thing\n", text)
        self.assertNotIn("### Features", text)

    def test_empty_sections_are_omitted(self) -> None:
        text = render_release_notes("1.0.1", ["fix: a"])
        self.assertNotIn("BREAKING", text)
        self.assertNotIn("Features", text)
        self.assertNotIn("Other Changes", text)

    def test_no_commits_render_placeholder(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo changes.\n")

    def test_non_conventional_uses_first_line(self) -> None:
        text = render_release_notes("1.0.0", ["Tidy things\n\nlong body"])
        self.assertIn("### Other Changes\n\n- Tidy things\n", text)

    def test_deterministic_output(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )

    def test_invalid_version_raises_value_error(self) -> None:
        for bad in ("", "   ", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes(bad, [])  # type: ignore[arg-type]

    def test_invalid_commits_raise(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])


if __name__ == "__main__":
    unittest.main()
