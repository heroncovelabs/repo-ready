import unittest

from repo_ready.changelog_builder_d27o9b_132 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ParsedCommit(subject="handle empty input", type="fix"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Loads YAML instead of INI.\n"
            "\n"
            "BREAKING CHANGE: INI files are no longer read\n"
            "and must be converted.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "INI files are no longer read and must be converted."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_breaking_text_in_body_prose_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
            "fix(a)(b): double scope",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Rework everything\n\nBREAKING CHANGE: all of it")
        self.assertFalse(commit.breaking)

    def test_crlf_line_endings(self) -> None:
        commit = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(commit.breaking_note, "b")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestBumpLevel(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertIsNone(bump_level([parse_commit("docs: x"), parse_commit("Tidy")]))
        self.assertEqual(bump_level([parse_commit("fix: x")]), "patch")
        self.assertEqual(
            bump_level([parse_commit("feat: x"), parse_commit("fix: y")]), "minor"
        )
        self.assertEqual(
            bump_level([parse_commit("fix: y"), parse_commit("feat: x")]), "minor"
        )
        self.assertEqual(bump_level([parse_commit("chore!: x")]), "major")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "perf!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update deps"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["feat: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat(core)!: a"]), "0.1.0")
        self.assertEqual(next_version("0.4.2", ["chore: a"]), "0.4.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "docs(api): clarify limits",
        "feat: add --json flag",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "refactor(core)!: rename Loader",
    ]

    def test_grouped_output(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now raise\n"
            "- **core:** rename Loader\n"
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
            "- **docs(api):** clarify limits\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_output_is_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
