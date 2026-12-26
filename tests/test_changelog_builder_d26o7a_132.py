import unittest

from repo_ready.changelog_builder_d26o7a_132 import (
    ConventionalCommit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input", breaking=False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger explanation.")
        assert commit is not None
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertEqual(commit.body, "Longer explanation.")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        commit = parse_commit("Feat(UI): add dark mode")
        assert commit is not None
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "UI")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Reads TOML now.\n"
            "\n"
            "BREAKING CHANGE: the INI format is no longer\n"
            "supported.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the INI format is no longer supported.")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["docs: typo", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "abc"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "chore: bump deps",
        "feat: add --json flag",
        "refactor(api)!: drop v1 endpoints",
        "fix: x\n\nBREAKING CHANGE: config moved to TOML",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- config moved to TOML\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes(self.MESSAGES, "2.0.0"), expected)

    def test_output_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes(self.MESSAGES, "2.0.0"),
            render_release_notes(list(reversed(self.MESSAGES)), "2.0.0"),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes(["fix: a"], "1.0.1"),
            "## 1.0.1\n\n### Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes([], "1.0.0"), "## 1.0.0\n\n_No changes._\n")

    def test_build_changelog(self) -> None:
        version, notes = build_changelog("0.3.1", iter(["feat(core): b", "fix: a"]))
        self.assertEqual(version, "0.3.2")
        self.assertTrue(notes.startswith("## 0.3.2\n"))
        self.assertIn("- **core:** b", notes)


if __name__ == "__main__":
    unittest.main()
