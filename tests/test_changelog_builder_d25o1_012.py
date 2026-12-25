import unittest

from repo_ready.changelog_builder_d25o1_012 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config keys are now\n"
            "snake_case\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config keys are now snake_case"
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: no").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat:",
            "feat(scope: oops",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0])


class TestNextVersion(unittest.TestCase):
    def test_bumps_from_stable_version(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "fix!: c"], "2.0.0"),
            (["docs: d", "fix: a\n\nBREAKING CHANGE: e"], "2.0.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", messages), expected)

    def test_no_bump_for_other_and_non_conventional(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["chore: deps", "Update README", ""]), "1.2.3"
        )
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat!: redo api"]), "0.4.0")
        self.assertEqual(
            next_version("0.3.1", ["fix: x\n\nBREAKING CHANGE: y"]), "0.4.0"
        )

    def test_pre_1_0_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_accepts_v_prefix(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "1.1.0")

    def test_rejects_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(cli): exit code on error",
        "feat: add --json flag",
        "chore: bump deps",
        "feat(api)!: remove legacy route",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now rejected",
        "feat(cli): colour output",
    ]

    def test_grouped_order_and_content(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy route\n"
            "- empty files now rejected\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** colour output\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_output_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_groups_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
