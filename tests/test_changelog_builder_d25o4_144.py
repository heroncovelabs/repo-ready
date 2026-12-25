import unittest

from repo_ready.changelog_builder_d25o4_144 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("docs(readme): fix typo")
        self.assertEqual(commit.type, "docs")
        self.assertEqual(commit.scope, "readme")
        self.assertEqual(commit.subject, "fix typo")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking_with_subject_as_description(self) -> None:
        commit = parse_commit("feat!: drop legacy api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "drop legacy api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(api)!: drop v1 endpoints\n"
            "\n"
            "Body line.\n"
            "\n"
            "BREAKING CHANGE: v1 routes are removed"
        )
        commit = parse_commit(message)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "v1 routes are removed")
        self.assertEqual(commit.body, "Body line.")
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "v1 routes are removed"),)
        )

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        commit = parse_commit("fix: tighten parsing\n\nBREAKING-CHANGE: strict mode")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.breaking_description, "strict mode")

    def test_other_footers_do_not_mark_breaking(self) -> None:
        commit = parse_commit("fix: a bug\n\nReviewed-by: Ada")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, (("Reviewed-by", "Ada"),))

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update stuff\n\nMore words here.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update stuff")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "More words here.")

    def test_non_conventional_bang_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("feat !: spaced bang").breaking)

    def test_crlf_messages_are_normalized(self) -> None:
        commit = parse_commit("feat: crlf\r\n\r\nBREAKING CHANGE: yes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "yes")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"fix: x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestNextVersionPostOne(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")

    def test_breaking_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: deps", "Update stuff"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_non_conventional_commits_are_ignored(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Add a feature", "fix: real"]), "1.2.4")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_parsed_commits_are_accepted(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")


class TestNextVersionPreOne(unittest.TestCase):
    def test_feat_bumps_patch_below_one(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), "0.2.4")

    def test_fix_bumps_patch_below_one(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_breaking_bumps_minor_below_one(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: a"]), "0.3.0")

    def test_breaking_footer_bumps_minor_below_one(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["fix: a", "feat: b\n\nBREAKING CHANGE: c"]),
            "0.3.0",
        )

    def test_no_releasable_commits_below_one(self) -> None:
        self.assertEqual(next_version("0.2.3", ["docs: only"]), "0.2.3")

    def test_zero_zero_patch(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: first"]), "0.0.1")


class TestNextVersionErrors(unittest.TestCase):
    def test_malformed_base_raises_value_error(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "a.b.c", "1.2.3-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_non_string_base_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_commits_must_be_a_list(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order_and_content(self) -> None:
        commits = [
            "fix: crash",
            "feat(ui): dark mode",
            "feat!: drop py3.8\n\nBREAKING CHANGE: needs 3.9",
            "chore: deps",
            "refactor(core): split",
        ]
        expected = (
            "## [1.0.0] - 2024-01-02\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- drop py3.8\n"
            "  - BREAKING CHANGE: needs 3.9\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui**: dark mode\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- deps\n"
            "- **core**: split\n"
        )
        self.assertEqual(render_release_notes("1.0.0", commits, "2024-01-02"), expected)

    def test_group_order_is_independent_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", ["fix: a", "feat: b"])
        reverse = render_release_notes("1.0.0", ["feat: b", "fix: a"])
        self.assertEqual(forward, reverse)
        self.assertLess(forward.index("Features"), forward.index("Bug Fixes"))

    def test_empty_groups_are_omitted(self) -> None:
        text = render_release_notes("0.1.1", ["fix: only"])
        self.assertEqual(text, "## [0.1.1]\n\n### Bug Fixes\n\n- only\n")

    def test_no_commits_and_no_date(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", []), "## [2.0.0]\n")

    def test_non_conventional_goes_to_other(self) -> None:
        text = render_release_notes("1.0.0", ["Update stuff"])
        self.assertIn("### Other Changes\n\n- Update stuff\n", text)

    def test_breaking_without_description_uses_subject(self) -> None:
        text = render_release_notes("2.0.0", ["refactor!: rename"])
        self.assertIn("### BREAKING CHANGES\n\n- rename\n", text)
        self.assertNotIn("BREAKING CHANGE:", text)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("", ["fix: a"])
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", ["fix: a"], "2024-13-01")
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", ["fix: a"], "20240101")
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])
        with self.assertRaises(TypeError):
            render_release_notes(None, ["fix: a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["fix: a"], 20240101)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
