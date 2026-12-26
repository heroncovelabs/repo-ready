import unittest

from repo_ready.changelog_builder_d26o8a_168 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertIsNotNone(commit)
        assert commit is not None
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalised_to_lowercase(self) -> None:
        commit = parse_commit("Feat(ui): add dark mode")
        assert commit is not None
        self.assertEqual(commit.type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Explains the change.\n"
            "\n"
            "BREAKING CHANGE: config files must now be YAML\n"
            "and live in the project root.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must now be YAML and live in the project root.",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_breaking_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        assert commit is not None
        self.assertFalse(commit.breaking)

    def test_non_conventional_messages(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into feature",
            "fix:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: a\n\nBREAKING CHANGE: removed option"]
        self.assertEqual(next_version("v1.4.0", commits), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: typo", "Update README", "chore(deps): bump"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertIsNone(bump_level(commits))
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "Update README",
        "fix(cli): exit code on error",
        "docs(readme): add install steps",
        "feat: add JSON output",
        "fix: crash on empty file",
        "feat(api)!: remove legacy endpoint",
        "chore: tidy\n\nBREAKING CHANGE: drops Python 3.8",
        "feat(cli): colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes(self.COMMITS, "2.0.0", date="2026-12-26")
        expected = (
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drops Python 3.8\n"
            "- **api:** remove legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- add JSON output\n"
            "- **cli:** colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **readme:** add install steps (docs)\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes(self.COMMITS, "2.0.0"),
            render_release_notes(list(reversed(self.COMMITS)), "2.0.0"),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes(["fix: a"], "1.0.1")
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes([], "1.0.0"), "## 1.0.0\n\n_No notable changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
