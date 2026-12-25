import unittest

from repo_ready.changelog_builder_d25o4_120 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n\n"
            "Explain the change.\n\n"
            "Reviewed-by: Z\n"
            "BREAKING CHANGE: the `extends` key\n"
            "  is no longer supported\n"
            "Refs #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `extends` key is no longer supported"
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: env vars renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "env vars renamed")

    def test_breaking_text_in_body_paragraph_is_not_a_footer(self) -> None:
        commit = parse_commit(
            "fix: x\n\nBREAKING CHANGE: mentioned in body\n\nRefs #1\nmore prose"
        )
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into feature",
            "fix:missing space",
            "feat(): empty scope",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n  ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a", "feat!: b"], "2.0.0"),
            (["fix: a", "feat: b\n\nBREAKING CHANGE: c"], "2.0.0"),
            (["fix: a", "feat(ui): b"], "1.3.0"),
            (["docs: a", "perf: b"], "1.2.4"),
            (["fix(core): a"], "1.2.4"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["feat!: b"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: c"], "0.5.0"),
            (["feat: b"], "0.4.3"),
            (["fix: a"], "0.4.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.2", commits), expected)

    def test_pre_1_0_never_reaches_1_0_automatically(self) -> None:
        self.assertEqual(next_version("0.9.9", ["feat!: big"]), "0.10.0")

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: a", "chore(deps): b", "Update README"]
        self.assertEqual(next_version("v1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add search",
        "fix: typo in help",
        "feat!: remove legacy flag",
        "feat(config): loader\n\nBREAKING CHANGE: `extends` removed",
        "feat: dark mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 - 2026-12-25\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **config:** `extends` removed\n"
            "- remove legacy flag\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add search\n"
            "- dark mode\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- typo in help\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: bump deps\n"
        )
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(notes, expected)

    def test_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix(db): close pool"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- **db:** close pool\n")

    def test_scoped_other_change(self) -> None:
        notes = render_release_notes("1.0.0", ["docs(readme): usage"])
        self.assertIn("- **readme:** docs: usage\n", notes)

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
