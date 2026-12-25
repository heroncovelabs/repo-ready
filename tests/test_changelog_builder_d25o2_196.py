import unittest

from repo_ready.changelog_builder_d25o2_196 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(commit, ConventionalCommit("feat", None, "add login"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nDetails here.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Body text.\n\n"
            "BREAKING CHANGE: config keys are now\n"
            "snake_case.\n"
            "Refs: #12"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config keys are now snake_case.")

    def test_breaking_change_hyphen_footer_with_bang(self) -> None:
        commit = parse_commit(
            "chore!: bump runtime\n\nBREAKING-CHANGE: needs Python 3.11"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "needs Python 3.11")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat():  empty scope",
            "feat: ",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0].strip())

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: removed"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", ["docs: a", "Update README"]), "1.0.0")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v2.0.9", ["feat(cli): x"]), "v2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(parser): handle empty input",
        "feat(cli): add --json flag",
        "chore: tidy",
        "feat: support config files\n\nBREAKING CHANGE: old flags removed",
        "fix: off-by-one",
        "feat(api)!: rename endpoints",
        "feat: add export",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.MESSAGES, date="2026-12-25")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-25\n\n"
            "### Breaking Changes\n\n"
            "- old flags removed\n"
            "- **api:** rename endpoints\n\n"
            "### Features\n\n"
            "- add export\n"
            "- **cli:** add --json flag\n\n"
            "### Bug Fixes\n\n"
            "- off-by-one\n"
            "- **parser:** handle empty input\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- tidy\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        expected = render_release_notes("2.0.0", self.MESSAGES)
        self.assertEqual(
            render_release_notes("2.0.0", reversed(self.MESSAGES)), expected
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(
            render_release_notes("0.1.1", []), "## 0.1.1\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
