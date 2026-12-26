import unittest

from repo_ready.changelog_builder_d26o7c_020 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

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
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: allow config objects\n"
            "\n"
            "The loader now accepts dicts.\n"
            "\n"
            "BREAKING CHANGE: `extends` keys are now resolved\n"
            "relative to the config file.\n"
            "Reviewed-by: Z\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "`extends` keys are now resolved relative to the config file.",
        )
        self.assertIn("The loader now accepts dicts.", commit.body)

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output format changed")

    def test_breaking_footer_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "fix: ",
            "Merge branch 'main' into dev",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_footer_is_not_breaking(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: faster"], "1.2.4"),
            (["feat: a", "fix: b"], "1.3.0"),
            (["feat!: a"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
            (["docs: a", "chore: b"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1"),
            (["feat: a"], "0.4.1"),
            (["feat(api)!: a"], "0.5.0"),
            (["chore: a\n\nBREAKING CHANGE: b"], "0.5.0"),
            (["docs: a"], "0.4.0"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.0", commits), expected)

    def test_zero_zero_versions(self) -> None:
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")
        self.assertEqual(next_version("0.0.1", ["feat: a"]), "0.0.2")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.0.0", ["Update README"]), "1.0.0")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        commits = [parse_commit("feat: a")]
        self.assertEqual(next_version("v1.0.0", commits), "1.1.0")

    def test_rejects_invalid_base(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api)!: remove legacy endpoint",
    ]

    def test_grouped_markdown(self) -> None:
        expected = (
            "## 2.0.0 - 2026-12-26\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **api:** remove legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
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
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-12-26"), expected
        )

    def test_output_is_independent_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: one"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")

    def test_accepts_parsed_commits(self) -> None:
        commit = ConventionalCommit(type="feat", scope="ui", subject="dark mode")
        notes = render_release_notes("1.1.0", [commit])
        self.assertIn("### Features\n\n- **ui:** dark mode\n", notes)


if __name__ == "__main__":
    unittest.main()
