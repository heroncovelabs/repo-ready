import unittest

from repo_ready.changelog_builder_d25o5_183 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and YAML is no longer read.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "config files must be TOML and YAML is no longer read.",
        )

    def test_breaking_change_hyphen_footer_with_bang(self) -> None:
        commit = parse_commit("fix!: rename flag\n\nBREAKING-CHANGE: --old is now --new")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "--old is now --new")

    def test_footer_token_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(
            parse_commit("Update README\n\nBREAKING CHANGE: ignored").subject,
            "Update README",
        )


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: a\n\nBREAKING CHANGE: removed option"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_zero_major_rules(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", ["feat(cli): add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: x"]), "0.1.0")

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: readme", "chore(ci): bump", "Random message"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(io): close files",
        "feat(cli): add --json",
        "Merge pull request #7",
        "feat!: drop python 3.10",
        "fix: off by one\n\nBREAKING CHANGE: indexes now start at 1",
        "feat: colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 1.0.0 (2026-12-25)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.10\n"
            "- indexes now start at 1\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json\n"
            "- colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **io:** close files\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- Merge pull request #7\n"
        )
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS, date="2026-12-25"), expected
        )

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.COMMITS)
        second = render_release_notes("1.0.0", list(self.COMMITS))
        self.assertEqual(first, second)

    def test_omits_empty_sections(self) -> None:
        notes = render_release_notes("0.1.1", ["fix(core): patch"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- **core:** patch\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []), "## 0.1.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
