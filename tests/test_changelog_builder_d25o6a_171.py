import unittest

from repo_ready.changelog_builder_d25o6a_171 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support scopes\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `settings` key is renamed\n"
            "to `options`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `settings` key is renamed to `options`."
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: behaviour changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "behaviour changed")

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:no space", "feat(): empty scope", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("v1.2.3", ["docs: d\n\nBREAKING CHANGE: e"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.3", ["feat(api)!: a"]), "0.1.0")

    def test_no_bump(self) -> None:
        commits = ["docs: a", "chore(ci): b", "Merge branch 'main'"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on failure",
        "feat(parser): support scopes",
        "Update README",
        "feat: add --json flag",
        "fix: typo in help",
        "feat(api)!: remove v1 routes",
        "refactor: split module\n\nBREAKING CHANGE: `load` moved to `io.load`",
    ]

    def test_grouped_ordered_output(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-26\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- split module: `load` moved to `io.load`\n"
            "- **api:** remove v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support scopes\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo in help\n"
            "- **cli:** exit code on failure\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(render_release_notes("0.1.1", []), "## 0.1.1\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
