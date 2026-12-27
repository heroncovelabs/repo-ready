import unittest

from repo_ready.changelog_builder_d27o10c_194 import (
    ConventionalCommit,
    next_version,
    parse_commit_message,
    render_release_notes,
)


class TestParseCommitMessage(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit_message("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())

    def test_type_is_lower_cased_and_empty_scope_is_none(self) -> None:
        commit = parse_commit_message("FIX(): trim whitespace")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)

    def test_body_is_separated_from_footers(self) -> None:
        commit = parse_commit_message("fix: handle empty\n\nLong\nexplanation.\n\nRefs: #12")
        self.assertEqual(commit.body, "Long\nexplanation.")
        self.assertEqual(commit.footers, (("Refs", "#12"),))

    def test_crlf_line_endings_are_accepted(self) -> None:
        commit = parse_commit_message("fix: a\r\n\r\nNote: b\r\n")
        self.assertEqual(commit.subject, "a")
        self.assertEqual(commit.footers, (("Note", "b"),))

    def test_returns_dataclass_instance(self) -> None:
        self.assertIsInstance(parse_commit_message("chore: tidy"), ConventionalCommit)

    def test_breaking_bang_marker_marks_breaking(self) -> None:
        commit = parse_commit_message("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.group, "Breaking Changes")

    def test_breaking_change_footer_marks_breaking(self) -> None:
        commit = parse_commit_message("feat: new parser\n\nBREAKING CHANGE: config keys renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config keys renamed",))
        self.assertEqual(commit.group, "Breaking Changes")

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        commit = parse_commit_message("fix: parser\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output format changed",))

    def test_breaking_footer_on_non_feat_still_breaking(self) -> None:
        commit = parse_commit_message("chore(deps): bump lib\n\nBREAKING CHANGE: needs python 3.12")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "chore")

    def test_multiline_breaking_footer_value_continues(self) -> None:
        commit = parse_commit_message(
            "feat: x\n\nBREAKING CHANGE: first line\n  second line"
        )
        self.assertEqual(commit.breaking_notes, ("first line\nsecond line",))

    def test_footer_without_breaking_token_is_not_breaking(self) -> None:
        commit = parse_commit_message("fix: x\n\nReviewed-by: Someone")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, (("Reviewed-by", "Someone"),))

    def test_breaking_word_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit_message("fix: x\n\nBREAKING CHANGE: mentioned in prose\nmore prose")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())

    def test_non_conventional_subject_returns_none(self) -> None:
        for message in ("Update README", "Merge branch 'main'", "feat add thing", "feat:no-space", ": empty type", "fix(scope: x"):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit_message(message))

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit_message("fix:   "))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_message(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_stable_feature_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x", "feat(a): y"]), "1.3.0")

    def test_stable_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix!: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_no_commits_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: x"]), "1.2.4")

    def test_pre_one_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_pre_one_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_one_feature_bumps_patch_not_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(cli): add flag"]), "0.4.3")

    def test_pre_one_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_pre_one_breaking_with_feature_bumps_minor_once(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat!: b"]), "0.5.0")

    def test_invalid_base_raises(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "abc", "", None):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: x"])  # type: ignore[arg-type]

    def test_non_string_message_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_order_breaking_features_fixes_other(self) -> None:
        text = render_release_notes(
            "2.0.0",
            "2024-03-01",
            [
                "chore: tidy",
                "fix: a bug",
                "feat: a thing",
                "feat!: remove old api",
            ],
        )
        self.assertEqual(
            text,
            "## [2.0.0] - 2024-03-01\n\n"
            "### Breaking Changes\n\n- remove old api\n\n"
            "### Features\n\n- a thing\n\n"
            "### Fixes\n\n- a bug\n\n"
            "### Other Changes\n\n- tidy\n",
        )

    def test_breaking_before_features_even_when_listed_later(self) -> None:
        text = render_release_notes("1.0.0", "2024-01-02", ["feat: x", "feat: y\n\nBREAKING CHANGE: z"])
        self.assertLess(text.index("### Breaking Changes"), text.index("### Features"))

    def test_scoped_entries_render_bold_scope(self) -> None:
        text = render_release_notes("1.0.0", "2024-01-02", ["fix(parser): trim", "feat: plain"])
        self.assertIn("- **parser:** trim", text)
        self.assertIn("- plain", text)

    def test_breaking_footer_note_is_listed(self) -> None:
        text = render_release_notes(
            "2.0.0", "2024-01-02", ["fix(core): rework\n\nBREAKING CHANGE: config moved"]
        )
        self.assertIn("### Breaking Changes\n\n- **core:** rework\n  - BREAKING: config moved\n", text)

    def test_non_conventional_message_goes_to_other_verbatim(self) -> None:
        text = render_release_notes("1.0.1", "2024-01-02", ["Merge branch 'x'\n\nbody"])
        self.assertEqual(
            text,
            "## [1.0.1] - 2024-01-02\n\n### Other Changes\n\n- Merge branch 'x'\n",
        )

    def test_empty_release_has_placeholder(self) -> None:
        text = render_release_notes("0.1.0", "2024-01-02", [])
        self.assertEqual(text, "## [0.1.0] - 2024-01-02\n\n_No notable changes._\n")

    def test_is_deterministic(self) -> None:
        messages = ["fix: b", "feat(x): a", "docs: c"]
        self.assertEqual(
            render_release_notes("1.0.0", "2024-01-02", messages),
            render_release_notes("1.0.0", "2024-01-02", list(messages)),
        )

    def test_invalid_date_raises(self) -> None:
        for date in ("2024-02-30", "24-01-02", "2024/01/02", ""):
            with self.subTest(date=date):
                with self.assertRaises(ValueError):
                    render_release_notes("1.0.0", date, [])

    def test_blank_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", "2024-01-02", [])


if __name__ == "__main__":
    unittest.main()
