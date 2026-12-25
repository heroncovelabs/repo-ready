import unittest

from repo_ready.changelog_builder_d25o5_032 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites loading.\n"
            "\n"
            "BREAKING CHANGE: `extends` key is removed\n"
            "  use `include` instead\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "`extends` key is removed use `include` instead")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y changed")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_breaking_footer_in_header_is_ignored(self) -> None:
        commit = parse_commit("BREAKING CHANGE: not a header")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "fix:missing space", "feat(): empty scope", "update"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message)

    def test_empty_message(self) -> None:
        self.assertEqual(parse_commit("  \n"), Commit(subject=""))


class TestVersions(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "x1.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_bump_level(self) -> None:
        self.assertEqual(bump_level([parse_commit("fix: a"), parse_commit("feat: b")]), "minor")
        self.assertEqual(bump_level([parse_commit("perf: a")]), "patch")
        self.assertEqual(bump_level([parse_commit("docs: a"), parse_commit("wip")]), None)
        self.assertEqual(bump_level([parse_commit("chore!: a")]), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix(x)!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: d\n\nBREAKING CHANGE: moved"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: break"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["docs: readme", "Merge pull request #1"]), "v1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v0.9.9", ["feat: a"]), "v0.9.10")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [Commit(subject="x", type="feat")]), "2.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(api): add pagination",
        "Merge branch 'release'",
        "feat!: drop python 3.8",
        "fix: typo in help",
        "feat(core): faster scan\n\nBREAKING CHANGE: scan() is now async",
        "feat: dark mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 1.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.8\n"
            "- **core:** faster scan (scan() is now async)\n"
            "\n"
            "### Features\n"
            "\n"
            "- dark mode\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo in help\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge branch 'release'\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("1.0.0", self.COMMITS, date="2026-01-02"), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_and_messages_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: one", ""])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- one\n")
        self.assertEqual(render_release_notes("0.1.1", []), "## 0.1.1\n")


if __name__ == "__main__":
    unittest.main()
