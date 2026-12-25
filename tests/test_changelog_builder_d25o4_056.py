import unittest

from repo_ready.changelog_builder_d25o4_056 import (
    bump_kind,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_feature(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())

    def test_scope_and_type_is_lowercased(self) -> None:
        commit = parse_commit("FIX(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.description, "handle empty input")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_description, "drop v1 endpoint")

    def test_breaking_change_footer(self) -> None:
        message = (
            "fix: change default\n"
            "\n"
            "Body text here.\n"
            "\n"
            "BREAKING CHANGE: the default is now strict"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.body, "Body text here.")
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "the default is now strict"),)
        )
        self.assertEqual(commit.breaking_description, "the default is now strict")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("chore: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)

    def test_non_breaking_footer_is_kept(self) -> None:
        commit = parse_commit("fix: x\n\nRefs: 123")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, (("Refs", "123"),))

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme\n\nmore text")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "Update the readme")
        self.assertEqual(commit.body, "more text")
        self.assertFalse(commit.breaking)

    def test_missing_description_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_empty_message_is_non_conventional(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.description, "")

    def test_crlf_message(self) -> None:
        commit = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "b")

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"feat: x", 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in commits], ["fix", "feat"])
        self.assertEqual(parse_commits([]), [])

    def test_parse_commits_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")


class TestParseVersion(unittest.TestCase):
    def test_valid_versions(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))
        self.assertEqual(parse_version(" 2.0.1 "), (2, 0, 1))

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "a.b.c", "1.2.3-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestBumpKind(unittest.TestCase):
    def test_empty_list_is_none(self) -> None:
        self.assertEqual(bump_kind([]), "none")

    def test_highest_bump_wins(self) -> None:
        self.assertEqual(bump_kind(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_kind(["feat: a", "feat!: b"]), "major")

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(bump_kind(["docs: a", "chore(ci): b"]), "none")

    def test_non_conventional_does_not_bump(self) -> None:
        self.assertEqual(bump_kind(["just some text"]), "none")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(bump_kind([parse_commit("fix: a")]), "patch")

    def test_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            bump_kind([42])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a", "fix: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        message = "refactor: rework\n\nBREAKING CHANGE: config moved"
        self.assertEqual(next_version("1.4.2", [message]), "2.0.0")

    def test_no_relevant_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "not conventional"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_is_normalised(self) -> None:
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_pre_one_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: drop"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "0.3.0")

    def test_pre_one_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: add"]), "0.2.4")

    def test_pre_one_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_pre_one_without_commits_is_unchanged(self) -> None:
        self.assertEqual(next_version("0.0.0", []), "0.0.0")

    def test_zero_major_boundary_to_one(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: x"]), "0.10.0")

    def test_malformed_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order(self) -> None:
        notes = render_release_notes(
            "2.0.0",
            [
                "chore: tidy",
                "fix: small bug",
                "feat: new thing",
                "feat!: removed old api",
                "random text",
            ],
        )
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- removed old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- new thing\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- small bug\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- random text\n"
            "- tidy\n"
        )
        self.assertEqual(notes, expected)

    def test_scope_and_breaking_footer_entries(self) -> None:
        notes = render_release_notes(
            "1.0.0",
            ["fix(core): patch it\n\nBREAKING CHANGE: new default"],
        )
        self.assertIn("### Breaking changes\n\n- **core**: patch it (new default)\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_entries_are_sorted_deterministically(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: b", "fix: a"])
        self.assertLess(notes.index("- a"), notes.index("- b"))
        self.assertEqual(notes, render_release_notes("1.0.1", ["fix: a", "fix: b"]))

    def test_empty_commit_list(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []),
            "## [0.1.0]\n\nNo notable changes.\n",
        )

    def test_invalid_version_inputs(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("", [])
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])
        with self.assertRaises(TypeError):
            render_release_notes(None, [])  # type: ignore[arg-type]

    def test_rejects_non_string_commit(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", [3])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
