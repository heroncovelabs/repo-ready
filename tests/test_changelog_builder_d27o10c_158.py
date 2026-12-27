import unittest

from repo_ready.changelog_builder_d27o10c_158 import (
    ConventionalCommit,
    build_release_notes,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input")
        )
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit("FEAT(api): x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "a list of strings\n"
            "Refs: #123\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now a list of strings"
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat add thing", "fix(): ", "Merge branch 'main'"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: d\n\nBREAKING CHANGE: e"]), "2.0.0"
        )

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(bump_kind("0.4.0", ["feat!: break"]), "minor")
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: repair"]), "0.4.3")
        self.assertEqual(
            next_version("0.0.1", ["fix: x\n\nBREAKING CHANGE: y"]), "0.1.0"
        )

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: readme", "Random commit", "chore(deps): bump"]
        self.assertIsNone(bump_kind("1.0.0", commits))
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.9", ["fix: a"]), "2.0.10")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(parser): handle tabs",
        "feat: add export",
        "Update README",
        "feat(cli)!: rename --out",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api): add pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **feat(cli):** rename --out\n"
            "- **fix:** crash on empty file — empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add pagination\n"
            "- add export\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore:** tidy\n"
            "- Update README\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = build_release_notes("1.4.0", self.COMMITS)
        backward = build_release_notes("1.4.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward[0], "2.0.0")

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: one"]),
            "## 0.1.1\n\n### Fixes\n\n- one\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
