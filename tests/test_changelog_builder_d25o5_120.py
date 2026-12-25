import unittest

from repo_ready.changelog_builder_d25o5_120 import (
    bump_level,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.body, "")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: spacing").type, "fix")

    def test_scope_is_parsed(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explains the change.\n"
            "\n"
            "BREAKING CHANGE: config files must be migrated"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must be migrated"
        )
        self.assertEqual(commit.body, "Explains the change.")

    def test_breaking_hyphen_footer_and_continuation(self) -> None:
        message = (
            "fix: tighten parsing\n"
            "\n"
            "BREAKING-CHANGE: inputs with tabs\n"
            "are now rejected"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "inputs with tabs are now rejected"
        )

    def test_breaking_footer_is_not_matched_in_body_text(self) -> None:
        message = "fix: note\n\nThe BREAKING CHANGE: word is mentioned here."
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme\n\nMore detail.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "More detail.")

    def test_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:add x").conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): x").conventional)

    def test_crlf_line_endings(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "b")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order_and_accepts_parsed(self) -> None:
        first = parse_commit("fix: a")
        result = parse_commits(["feat: b", first])
        self.assertEqual([c.type for c in result], ["feat", "fix"])
        self.assertIs(result[1], first)

    def test_parse_commits_rejects_bad_item(self) -> None:
        with self.assertRaises(ValueError):
            parse_commits(["feat: ok", "  "])
        with self.assertRaises(TypeError):
            parse_commits([42])  # type: ignore[list-item]


class TestBumpLevel(unittest.TestCase):
    def test_no_commits_gives_none(self) -> None:
        self.assertEqual(bump_level([], "1.2.3"), "none")

    def test_fix_is_patch(self) -> None:
        self.assertEqual(bump_level(["fix: a"], "1.2.3"), "patch")

    def test_feat_is_minor(self) -> None:
        self.assertEqual(bump_level(["feat: a", "fix: b"], "1.2.3"), "minor")

    def test_breaking_is_major(self) -> None:
        self.assertEqual(bump_level(["feat!: a", "fix: b"], "1.2.3"), "major")

    def test_breaking_footer_is_major(self) -> None:
        self.assertEqual(
            bump_level(["chore: x\n\nBREAKING CHANGE: y"], "2.0.0"), "major"
        )

    def test_other_types_and_non_conventional_do_not_bump(self) -> None:
        commits = ["docs: a", "chore(ci): b", "Random message"]
        self.assertEqual(bump_level(commits, "1.2.3"), "none")

    def test_non_conventional_breaking_text_does_not_bump(self) -> None:
        self.assertEqual(bump_level(["BREAKING CHANGE: nope"], "1.0.0"), "none")

    def test_pre_1_breaking_is_minor(self) -> None:
        self.assertEqual(bump_level(["feat!: a"], "0.4.2"), "minor")

    def test_pre_1_feature_is_patch(self) -> None:
        self.assertEqual(bump_level(["feat: a"], "0.4.2"), "patch")

    def test_pre_1_fix_is_patch(self) -> None:
        self.assertEqual(bump_level(["fix: a"], "0.4.2"), "patch")

    def test_bad_base_version_raises(self) -> None:
        for bad in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bump_level(["fix: a"], bad)

    def test_non_string_base_raises(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["fix: a"], None)  # type: ignore[arg-type]

    def test_string_commits_argument_raises(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("fix: a", "1.0.0")  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(core)!: a"]), "2.0.0")

    def test_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a"]), "1.2.3")

    def test_empty_commit_list_returns_base(self) -> None:
        self.assertEqual(next_version("0.9.1", []), "0.9.1")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove flag"]), "0.5.0")

    def test_pre_1_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_pre_1_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.4.3")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: a"]), "0.0.1")

    def test_zero_base_with_feature_and_breaking(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat: a", "feat!: b"]), "0.1.0")

    def test_large_components(self) -> None:
        self.assertEqual(next_version("10.20.30", ["fix: a"]), "10.20.31")
        self.assertEqual(next_version("9.99.99", ["feat!: a"]), "10.0.0")

    def test_deterministic_for_same_input(self) -> None:
        commits = ["feat: a", "fix(x): b"]
        self.assertEqual(
            next_version("1.0.0", commits), next_version("1.0.0", commits)
        )

    def test_bad_base_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered_and_grouped(self) -> None:
        commits = [
            "fix: small bug",
            "docs: readme",
            "feat(cli): add flag",
            "feat!: drop legacy api",
            "chore: tidy",
        ]
        expected = (
            "## [2.0.0] - 2026-01-15\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop legacy api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- small bug\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- tidy\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", commits, "2026-01-15"), expected
        )

    def test_empty_sections_are_omitted(self) -> None:
        text = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(text, "## [1.0.1]\n\n### Fixes\n\n- a\n")

    def test_no_commits_message(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", [], "2024-02-29"),
            "## [0.1.0] - 2024-02-29\n\n_No notable changes._\n",
        )

    def test_breaking_commit_only_listed_as_breaking(self) -> None:
        text = render_release_notes("2.0.0", ["feat!: x"])
        self.assertEqual(text.count("- x"), 1)
        self.assertNotIn("### Features", text)

    def test_non_conventional_goes_to_other(self) -> None:
        text = render_release_notes("1.0.0", ["Initial import"])
        self.assertIn("### Other Changes\n\n- Initial import\n", text)

    def test_accepts_parsed_commits(self) -> None:
        text = render_release_notes("1.0.0", parse_commits(["fix: a"]))
        self.assertIn("- a", text)

    def test_output_is_deterministic(self) -> None:
        commits = ["feat: b", "fix: a"]
        self.assertEqual(
            render_release_notes("1.0.0", commits, "2025-01-01"),
            render_release_notes("1.0.0", commits, "2025-01-01"),
        )

    def test_invalid_version_raises(self) -> None:
        for bad in ("1.0", "v1.0.0", "1.0.0-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes(bad, ["fix: a"])

    def test_invalid_date_raises(self) -> None:
        for bad in ("2023-02-29", "2024-1-01", "20240101", "yesterday", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes("1.0.0", ["fix: a"], bad)

    def test_non_string_date_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["fix: a"], 20240101)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
