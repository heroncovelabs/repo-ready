import unittest

from repo_ready.changelog_builder_d27o9b_196 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.is_conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "Refs: #12\n"
            "BREAKING CHANGE: config files must be TOML\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML")
        self.assertEqual(commit.subject, "new config loader")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nMore words.")
        self.assertFalse(commit.is_conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").is_conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").is_conventional)

    def test_empty_message(self) -> None:
        self.assertEqual(parse_commit(""), Commit(type=None, scope=None, subject=""))


class NextVersionTests(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        commits = ["fix: a", "feat: b", "chore: c\n\nBREAKING CHANGE: d"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(ui): b"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "docs: b"]), "1.4.3")

    def test_no_release_worthy_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: a", "Merge branch x"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.3", ["feat!: a"]), "0.5.0")

    def test_pre_1_0_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.3", ["feat: a"]), "0.4.4")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.3", ["fix: a"]), "0.4.4")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove legacy route",
        "feat: add export",
        "fix: crash on empty file",
        "feat(core): new engine\n\nBREAKING CHANGE: plugins must be rebuilt",
        "feat(api): pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy route\n"
            "- **core:** new engine: plugins must be rebuilt\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** chore: bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
