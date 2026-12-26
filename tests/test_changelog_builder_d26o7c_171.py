import unittest

from repo_ready.changelog_builder_d26o7c_171 import (
    Release,
    build_changelog,
    format_version,
    next_version,
    parse_commit,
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
        self.assertEqual(commit.footers, ())

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("feat(api): add endpoint")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add endpoint")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud").type, "feat")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = "feat: new auth\n\nBREAKING CHANGE: tokens are now opaque"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "tokens are now opaque")
        self.assertEqual(
            commit.footers,
            (("BREAKING CHANGE", "tokens are now opaque"),),
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: gone")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "gone")

    def test_other_footers_are_kept_and_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nReviewed-by: Zoe\nRefs #12")
        self.assertFalse(commit.breaking)
        self.assertEqual(
            commit.footers,
            (("Reviewed-by", "Zoe"), ("Refs", "12")),
        )

    def test_multiline_breaking_footer_keeps_continuation(self) -> None:
        message = "feat: x\n\nBREAKING CHANGE: first part\nsecond part"
        commit = parse_commit(message)
        self.assertEqual(commit.breaking_description, "first part\nsecond part")

    def test_crlf_line_endings(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b")
        self.assertEqual(commit.subject, "a")
        self.assertEqual(commit.breaking_description, "b")

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_raw_message_is_preserved(self) -> None:
        message = "fix: a\n\nBody text."
        self.assertEqual(parse_commit(message).raw, message)

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestVersionHelpers(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))
        self.assertEqual(parse_version("2.0.0-rc.1+build.7"), (2, 0, 0))

    def test_parse_version_rejects_invalid(self) -> None:
        for bad in ("1.2", "1", "01.2.3", "a.b.c", "", "1.2.3.4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_parse_version_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]

    def test_format_version(self) -> None:
        self.assertEqual(format_version((3, 0, 12)), "3.0.12")


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), ("1.2.4", "patch"))

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: a"]), ("1.2.4", "patch"))

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"]), ("1.3.0", "minor"))

    def test_breaking_bumps_major_and_resets_lower_parts(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), ("2.0.0", "major"))
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]),
            ("2.0.0", "major"),
        )

    def test_strongest_bump_wins(self) -> None:
        messages = ["fix: a", "feat(api): b", "fix: c", "feat!: d"]
        self.assertEqual(next_version("1.2.3", messages), ("2.0.0", "major"))
        self.assertEqual(
            next_version("1.2.3", ["fix: a", "feat: b"]), ("1.3.0", "minor")
        )

    def test_no_bump_returns_base_unchanged(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: tidy"]), ("1.2.3", "none"))
        self.assertEqual(next_version("1.2.3", ["docs: x"]), ("1.2.3", "none"))

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["Update stuff", "WIP"]), ("1.2.3", "none")
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(next_version("1.2.3", []), ("1.2.3", "none"))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(
            next_version("1.0.0", (m for m in ["fix: a"])), ("1.0.1", "patch")
        )

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), ("0.3.0", "minor"))
        self.assertEqual(
            next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"]),
            ("0.3.0", "minor"),
        )

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: x"]), ("0.2.4", "patch"))

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: x"]), ("0.2.4", "patch"))

    def test_zero_x_breaking_outranks_feature(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["feat: a", "fix!: b"]), ("0.3.0", "minor")
        )

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.9", ["feat!: x"]), ("0.1.0", "minor"))

    def test_one_zero_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), ("2.0.0", "major"))

    def test_invalid_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.2.3", [1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["fix: a", ""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order_and_content(self) -> None:
        notes = render_release_notes(
            "1.0.0", ["fix: b", "feat(ui): c", "feat!: d", "chore: e"]
        )
        self.assertEqual(
            notes,
            "## 1.0.0\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- d\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui:** c\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- b\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- e\n",
        )

    def test_breaking_description_is_appended(self) -> None:
        notes = render_release_notes(
            "2.0.0", ["feat: new auth\n\nBREAKING CHANGE: tokens are opaque"]
        )
        self.assertIn("### BREAKING CHANGES\n\n- new auth (tokens are opaque)\n", notes)
        self.assertNotIn("### Features", notes)

    def test_non_conventional_commits_go_to_other_changes(self) -> None:
        notes = render_release_notes("0.1.1", ["Tidy the code"])
        self.assertEqual(
            notes,
            "## 0.1.1\n\n### Other Changes\n\n- Tidy the code\n",
        )

    def test_empty_input(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## 1.0.0\n\nNo notable changes.\n",
        )

    def test_entries_keep_input_order(self) -> None:
        notes = render_release_notes("1.0.0", ["fix: second", "fix: first"])
        self.assertLess(notes.index("second"), notes.index("first"))

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("v1", ["fix: a"])

    def test_invalid_messages_raise(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [" "])


class TestBuildChangelog(unittest.TestCase):
    def test_combines_version_and_notes(self) -> None:
        release = build_changelog("1.2.3", ["feat(api): add route"])
        self.assertIsInstance(release, Release)
        self.assertEqual(release.version, "1.3.0")
        self.assertEqual(release.bump, "minor")
        self.assertEqual(
            release.notes,
            "## 1.3.0\n\n### Features\n\n- **api:** add route\n",
        )

    def test_zero_x_release(self) -> None:
        release = build_changelog("0.1.0", ["feat: x"])
        self.assertEqual(release.version, "0.1.1")
        self.assertEqual(release.bump, "patch")

    def test_no_bump_release(self) -> None:
        release = build_changelog("1.2.3", ["docs: readme"])
        self.assertEqual(release.version, "1.2.3")
        self.assertEqual(release.bump, "none")
        self.assertEqual(
            release.notes, "## 1.2.3\n\n### Other Changes\n\n- readme\n"
        )


if __name__ == "__main__":
    unittest.main()
