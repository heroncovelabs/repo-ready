import unittest

from repo_ready.changelog_builder_d25o6a_032 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input")
        )
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support scopes\n\nSome body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Body paragraph.\n\n"
            "BREAKING CHANGE: the old format\n"
            "is no longer read.\n"
            "Refs: #12"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the old format is no longer read."
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output changed")

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "fix: ",
            "Merge branch 'main' into dev\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0].strip() if message else "")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: readme", "chore: deps", "Random"]))
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "chore!: c"]), "major")

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["chore: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.3", ["feat!: a"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add pagination",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(core)!: rename settings",
        "feat: new format\n\nBREAKING CHANGE: old format removed",
        "chore(deps): bump lib",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-25\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- old format removed\n"
            "- **core:** rename settings\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- docs: update guide\n"
            "- chore(deps): bump lib\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
