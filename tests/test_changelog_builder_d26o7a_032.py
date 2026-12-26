import unittest

from repo_ready.changelog_builder_d26o7a_032 import (
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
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

    def test_scope_is_captured(self) -> None:
        commit = parse_commit("feat(parser): add footers")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "add footers")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud").type, "feat")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(api): new endpoint\n"
            "\n"
            "Longer explanation.\n"
            "\n"
            "BREAKING CHANGE: the old endpoint is removed\n"
            "Refs: 42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "the old endpoint is removed")
        self.assertEqual(commit.subject, "new endpoint")
        self.assertEqual(commit.body, "Longer explanation.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config key renamed")

    def test_breaking_footer_without_bang(self) -> None:
        commit = parse_commit("chore: cleanup\n\nBREAKING CHANGE: min python is 3.11")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "chore")

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: maybe")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme\n\nMore detail.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertEqual(commit.body, "More detail.")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_crlf_line_endings(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "b")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_parse_commits_preserves_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in commits], ["fix", "feat"])

    def test_parse_commits_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")

    def test_parse_commits_rejects_empty_item(self) -> None:
        with self.assertRaises(ValueError):
            parse_commits(["fix: a", ""])


class TestParseVersion(unittest.TestCase):
    def test_valid_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("0.0.0"), (0, 0, 0))

    def test_invalid_versions(self) -> None:
        for bad in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "1.2.3+b", "a.b.c", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_for_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): b", "fix: c"]), "1.3.0")

    def test_major_for_breaking_footer(self) -> None:
        message = "fix: a\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [message]), "2.0.0")

    def test_major_for_bang_on_scoped_commit(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(api)!: x"]), "2.0.0")

    def test_breaking_outranks_feat_and_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat!: b"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: x", "chore: y", "Random words"]), "1.2.3"
        )

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_non_conventional_commits_do_not_release(self) -> None:
        self.assertEqual(next_version("3.4.5", ["Fix the thing"]), "3.4.5")

    def test_pre_one_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix!: x"]), "0.3.0")

    def test_pre_one_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: x"]), "0.3.0")

    def test_pre_one_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: x"]), "0.2.4")

    def test_pre_one_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("0.2.3", ["ci: x"]), "0.2.3")

    def test_one_zero_zero_breaking_goes_to_zero_one_zero(self) -> None:
        self.assertEqual(next_version("0.0.9", ["feat!: x"]), "0.1.0")

    def test_bad_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["fix: a", " "])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "fix(core): handle x",
        "feat: add y",
        "chore: tidy",
        "feat(api)!: drop z",
    ]

    def test_grouped_output_exact(self) -> None:
        text = render_release_notes("1.0.0", self.MESSAGES, date="2024-05-01")
        self.assertEqual(
            text,
            "## [1.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop z\n"
            "\n"
            "### Features\n"
            "\n"
            "- add y\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **core:** handle x\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n",
        )

    def test_order_of_input_does_not_change_output(self) -> None:
        forward = render_release_notes("1.0.0", self.MESSAGES)
        backward = render_release_notes("1.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_breaking_entry_uses_footer_description(self) -> None:
        text = render_release_notes(
            "2.0.0", ["feat: new\n\nBREAKING CHANGE: old removed"]
        )
        self.assertIn("### Breaking Changes\n\n- old removed\n", text)
        self.assertNotIn("### Features", text)

    def test_empty_sections_are_omitted(self) -> None:
        text = render_release_notes("0.1.1", ["fix: only"])
        self.assertEqual(text, "## [0.1.1]\n\n### Fixes\n\n- only\n")

    def test_non_conventional_commit_goes_to_other(self) -> None:
        text = render_release_notes("0.1.0", ["Initial import"])
        self.assertEqual(text, "## [0.1.0]\n\n### Other Changes\n\n- Initial import\n")

    def test_no_messages_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## [1.0.0]\n")

    def test_invalid_version_raises(self) -> None:
        for bad in ("", "v1.0.0", "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes(bad, [])

    def test_invalid_date_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [], date="2024/05/01")
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", [], date=20240501)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
