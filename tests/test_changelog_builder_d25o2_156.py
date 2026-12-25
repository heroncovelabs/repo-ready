import unittest

from repo_ready.changelog_builder_d25o2_156 import (
    ConventionalCommit,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add login")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.footers, ())
        self.assertEqual(commit.body, "")

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(auth): switch tokens\n"
            "\n"
            "Body text here.\n"
            "\n"
            "BREAKING CHANGE: tokens are now opaque\n"
            "Refs: #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "tokens are now opaque")
        self.assertEqual(
            commit.footers,
            (("BREAKING CHANGE", "tokens are now opaque"), ("Refs", "#42")),
        )
        self.assertEqual(commit.body, "Body text here.")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_breaking_footer_without_blank_line_is_body(self) -> None:
        commit = parse_commit("fix: x\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())

    def test_multiline_footer_value_continues(self) -> None:
        commit = parse_commit(
            "feat: x\n\nBREAKING CHANGE: first line\nsecond line"
        )
        self.assertEqual(
            commit.breaking_description, "first line\nsecond line"
        )

    def test_crlf_messages_are_normalized(self) -> None:
        commit = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "b")

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the readme")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_non_conventional_with_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("misc change\n\nBREAKING CHANGE: gone")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "gone"),))

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n\n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, b"feat: x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_result_is_conventional_commit(self) -> None:
        self.assertIsInstance(parse_commit("fix: a"), ConventionalCommit)


class TestBumpKind(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertEqual(bump_kind([]), "none")
        self.assertEqual(bump_kind([parse_commit("chore: tidy")]), "none")
        self.assertEqual(bump_kind([parse_commit("docs: a")]), "none")
        self.assertEqual(bump_kind([parse_commit("fix: a")]), "patch")
        self.assertEqual(bump_kind([parse_commit("perf: a")]), "patch")
        self.assertEqual(
            bump_kind([parse_commit("fix: a"), parse_commit("feat: b")]), "minor"
        )
        self.assertEqual(
            bump_kind([parse_commit("feat: a"), parse_commit("fix!: b")]), "major"
        )

    def test_non_commit_items_raise(self) -> None:
        with self.assertRaises(TypeError):
            bump_kind(["feat: a"])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat(x)!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["docs: readme", "random"]), "1.2.3")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat: b"]), "0.4.3")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_pre_1_breaking_outranks_feature(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix!: b"]), "0.5.0")

    def test_pre_1_breaking_from_0_9_rolls_minor_over(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: a"]), "0.10.0")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_malformed_base_raises(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "a.b.c", "01.0.0", "1.0.0-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_non_string_base_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_single_string_messages_raise(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        messages = [
            "fix: crash on start",
            "misc tidy",
            "feat(ui): dark mode",
            "refactor!: drop legacy api",
            "feat: export csv",
        ]
        expected = (
            "## [1.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop legacy api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui:** dark mode\n"
            "- export csv\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- misc tidy\n"
        )
        self.assertEqual(render_release_notes("1.0.0", messages), expected)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", ["fix: a"]),
            "## [0.1.0]\n\n### Fixes\n\n- a\n",
        )

    def test_no_messages_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", []), "## [2.0.0]\n")

    def test_breaking_commit_is_listed_only_once(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: new api"])
        self.assertEqual(notes.count("new api"), 1)
        self.assertNotIn("### Features", notes)

    def test_output_is_deterministic(self) -> None:
        messages = ["fix: b", "feat: a"]
        self.assertEqual(
            render_release_notes("1.0.0", messages),
            render_release_notes("1.0.0", list(messages)),
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", ["fix: a"])
        with self.assertRaises(TypeError):
            render_release_notes(None, ["fix: a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
