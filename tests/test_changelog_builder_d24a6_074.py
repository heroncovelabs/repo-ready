import unittest

from repo_ready.changelog_builder_d24a6_074 import (
    SECTIONS,
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_note=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support tabs\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support tabs")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and live in the repo root.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML and live in the repo root.")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): empty scope", "", "WIP\n\nBREAKING CHANGE: no"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message.splitlines()[0] if message else "")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["docs: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge stuff"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): explain install",
        "fix(cli): exit code on error",
        "Merge pull request #4",
        "feat(api): add search",
        "feat!: new storage format\n\nBREAKING CHANGE: migrate data first",
        "fix: typo in help",
        "feat(cli): add --json",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- new storage format\n"
            "  - migrate data first\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add search\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo in help\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #4\n"
            "- **docs(readme):** explain install\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertIn("### Bug Fixes", notes)
        for title in SECTIONS:
            if title != "Bug Fixes":
                self.assertNotIn(f"### {title}", notes)

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
