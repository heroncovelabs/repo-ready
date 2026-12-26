import unittest

from repo_ready.changelog_builder_d26o7c_044 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support CRLF line endings")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support CRLF line endings")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config.ini is no longer read\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config.ini is no longer read")
        self.assertEqual(commit.subject, "new config format")

    def test_hyphenated_breaking_footer_with_crlf(self) -> None:
        commit = parse_commit("fix: x\r\n\r\nBREAKING-CHANGE: y changed\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y changed")

    def test_breaking_text_in_header_only_is_not_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: b", "chore!: c"], "2.0.0"),
            (["feat: b\n\nBREAKING CHANGE: gone"], "2.0.0"),
            (["docs: d", "chore(ci): e", "Update README"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", messages), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.2"),
            (["feat: b"], "0.4.2"),
            (["feat!: c"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
            (["docs: d"], "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", messages), expected)

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.3", ["feat!: x"]), "0.1.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: x"]), "1.1.0")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add pagination",
        "feat!: remove legacy mode",
        "fix: off-by-one\n\nBREAKING CHANGE: index starts at 1",
        "feat: add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- off-by-one (index starts at 1)\n"
            "- remove legacy mode\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: bump deps\n"
            "- Update README\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_output_is_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_groups_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", ["", "   "]),
            "## 1.0.0\n\n_No changes._\n",
        )


if __name__ == "__main__":
    unittest.main()
