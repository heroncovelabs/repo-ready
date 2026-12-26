import unittest

from repo_ready.changelog_builder_d26o8a_096 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            Commit(subject="handle empty input", type="fix", conventional=True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "a list of strings\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now a list of strings"
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_breaking_change_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
            (["docs: a", "chore(ci): b", "Random message"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat!: c"], "0.5.0"),
            (["feat: c\n\nBREAKING CHANGE: gone"], "0.5.0"),
            (["docs: a"], "0.4.1"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.1", commits), expected)

    def test_breaking_change_never_reaches_1_0_from_0_x(self) -> None:
        self.assertEqual(next_version("0.0.3", ["feat!: x"]), "0.1.0")
        self.assertEqual(next_version("0.0.3", ["feat: x"]), "0.0.4")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(api): add search",
        "Tweak things",
        "feat: add export",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api)!: remove legacy routes",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-26\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **api:** remove legacy routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tweak things\n"
            "- bump deps\n",
        )

    def test_output_is_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
