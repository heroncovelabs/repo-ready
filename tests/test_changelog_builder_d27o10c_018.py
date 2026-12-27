import unittest

from repo_ready.changelog_builder_d27o10c_018 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        c = parse_commit("feat: add login")
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add login")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.body, "")
        self.assertTrue(c.conventional)

    def test_scope_and_type_is_lowercased(self) -> None:
        c = parse_commit("Fix(api): handle nulls")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "handle nulls")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.scope, "core")

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new api\n\nSome body text.\n\nBREAKING CHANGE: the old call is gone"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "the old call is gone")
        self.assertEqual(c.body, "Some body text.")

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: config renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config renamed")

    def test_breaking_footer_without_description_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("feat: x\n\nBREAKING CHANGE:   ")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nMore detail here.")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertEqual(c.body, "More detail here.")
        self.assertFalse(c.breaking)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): x").conventional)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:x").conventional)

    def test_crlf_messages_parse(self) -> None:
        c = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(c.subject, "a")
        self.assertEqual(c.breaking_description, "b")

    def test_empty_message_rejected(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order(self) -> None:
        result = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in result], ["fix", "feat"])

    def test_parse_commits_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x", "feat: y"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: y", "feat: z"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        msg = "fix: y\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "2.0.0")

    def test_no_bumping_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "Random commit"]), "1.2.3")

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_v_prefix_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: x"]), "1.0.1")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_pre_1_breaking_footer_bumps_minor(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("0.4.2", [msg]), "0.5.0")

    def test_pre_1_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.5.0")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.9", ["fix!: x"]), "0.1.0")

    def test_one_zero_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["refactor!: x"]), "2.0.0")

    def test_pre_1_breaking_with_feat_and_fix_bumps_minor_once(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_pre_1_feat_and_fix_bump_minor_not_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a", "feat: b"]), "0.5.0")

    def test_breaking_footer_on_non_conventional_commit_does_not_bump(self) -> None:
        msg = "Random change\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [msg]), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        commit = ConventionalCommit(
            type="feat",
            scope=None,
            subject="x",
            breaking=False,
            breaking_description=None,
            body="",
            conventional=True,
        )
        self.assertEqual(next_version("1.0.0", [commit]), "1.1.0")

    def test_malformed_base_rejected(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "", "1.2.-3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])

    def test_non_string_base_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_bad_commit_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: a bug",
            "feat(ui): button",
            "feat!: drop old api",
            "something odd",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- drop old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui**: button\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- a bug\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- something odd\n"
            "- tidy\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_scoped_breaking_entry_with_footer(self) -> None:
        notes = render_release_notes(
            "2.0.0", ["feat(api)!: drop v1\n\nBREAKING CHANGE: v1 removed"]
        )
        self.assertIn(
            "### Breaking changes\n\n- **api**: drop v1 (v1 removed)\n", notes
        )
        self.assertNotIn("### Features", notes)

    def test_breaking_non_conventional_commit_is_other_change(self) -> None:
        notes = render_release_notes("1.0.1", ["Misc\n\nBREAKING CHANGE: gone"])
        self.assertIn("### Other changes\n\n- Misc\n", notes)
        self.assertNotIn("### Breaking changes", notes)

    def test_order_is_independent_of_input_order(self) -> None:
        a = ["fix: b", "fix: a", "feat: c"]
        self.assertEqual(
            render_release_notes("1.0.1", a),
            render_release_notes("1.0.1", list(reversed(a))),
        )

    def test_breaking_description_is_shown(self) -> None:
        notes = render_release_notes("2.0.0", ["fix: x\n\nBREAKING CHANGE: gone"])
        self.assertIn("### Breaking changes\n\n- x (gone)\n", notes)

    def test_empty_commit_list(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []),
            "## [0.1.0]\n\n_No notable changes._\n",
        )

    def test_malformed_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])

    def test_bad_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", [1])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
