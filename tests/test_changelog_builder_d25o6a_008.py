import unittest

from repo_ready.changelog_builder_d25o6a_008 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        commit = parse_commit("feat(api): add export endpoint")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add export endpoint")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        commit = parse_commit("Fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")

    def test_bang_marks_breaking_without_footer(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy loader")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config\n\nSome body text.\n\nBREAKING CHANGE: config file moved"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config file moved")
        self.assertEqual(commit.body, "Some body text.\n\nBREAKING CHANGE: config file moved")

    def test_breaking_hyphen_footer_with_continuation(self) -> None:
        message = "fix: tighten parser\n\nBREAKING-CHANGE: strict mode\nis now the default\nRefs: #12"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "strict mode is now the default")

    def test_empty_breaking_footer_still_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "")

    def test_footer_text_is_not_a_breaking_marker_in_subject(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE rules")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Update the README\n\nmore detail")
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the README")
        self.assertFalse(commit.breaking)
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.body, "more detail")

    def test_non_conventional_message_with_bad_scope_parentheses(self) -> None:
        commit = parse_commit("feat(): nothing")
        self.assertIsNone(commit.type)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit("feat:no space").type)

    def test_invalid_input_errors(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_commit("")
        with self.assertRaises(ValueError):
            parse_commit("   \n  ")

    def test_commit_is_frozen_dataclass(self) -> None:
        commit = parse_commit("fix: a")
        self.assertIsInstance(commit, ConventionalCommit)
        with self.assertRaises(Exception):
            commit.subject = "b"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_patch_for_perf(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")

    def test_minor_for_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_for_breaking_footer(self) -> None:
        commits = ["feat: a", "fix: b\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_major_for_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore(api)!: x"]), "2.0.0")

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat(ui): button"]), "1.1.0")
        self.assertEqual(next_version("1.0.0", ["fix(ui): button"]), "1.0.1")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update stuff", "WIP"]), "1.2.3")

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y", "ci: z"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_leading_v_is_accepted_and_removed(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: remove api"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_pre_1_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_pre_1_breaking_with_feat_and_fix(self) -> None:
        commits = ["fix: a", "feat: b", "feat!: c"]
        self.assertEqual(next_version("0.9.1", commits), "0.10.0")

    def test_one_to_zero_style_breaking_on_zero_zero_x(self) -> None:
        self.assertEqual(next_version("0.0.3", ["fix!: x"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for bad in ["1.2", "1.2.3.4", "a.b.c", "1.2.3-rc1", "", "01.2.3"]:
            with self.subTest(base=bad):
                with self.assertRaises(ValueError):
                    next_version(bad, ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_bad_commit_item_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])  # type: ignore[list-item]

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: crash on start",
            "feat: add search",
            "perf(db): faster query",
            "feat!: drop v1",
            "Random message",
        ]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "- **db:** faster query\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- Random message\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_breaking_commit_listed_once(self) -> None:
        out = render_release_notes("1.0.0", ["feat(api): x\n\nBREAKING CHANGE: y"])
        self.assertEqual(out.count("- **api:** x"), 1)
        self.assertNotIn("### Features", out)

    def test_empty_groups_omitted(self) -> None:
        out = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(out, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No notable changes._\n")

    def test_deterministic_for_same_input(self) -> None:
        commits = ["fix: b", "feat: a"]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", list(commits)))

    def test_version_is_normalized_and_validated(self) -> None:
        self.assertTrue(render_release_notes("v1.2.3", []).startswith("## 1.2.3\n"))
        with self.assertRaises(ValueError):
            render_release_notes("1.2", [])
        with self.assertRaises(TypeError):
            render_release_notes(None, [])  # type: ignore[arg-type]

    def test_single_string_and_bad_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", [None])  # type: ignore[list-item]

    def test_blank_commit_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])


if __name__ == "__main__":
    unittest.main()
