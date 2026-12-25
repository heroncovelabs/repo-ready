import unittest

from repo_ready.changelog_builder_d25o5_044 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nBody.\n\nBREAKING CHANGE: old keys are rejected\nRefs: #12"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "old keys are rejected")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", "", "Merge branch 'main'"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip().splitlines()[0] if message else "")

    def test_footer_ignored_for_non_conventional(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestVersions(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(["chore: tidy", "Update README"]))
        self.assertEqual(bump_level(["chore: tidy", "fix: a"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "docs!: c"]), "major")
        self.assertEqual(bump_level(["fix: a\n\nBREAKING CHANGE: d"]), "major")

    def test_next_version_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: a", "Not conventional"]), "1.2.3")

    def test_next_version_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["refactor!: a"]), "0.1.0")
        self.assertEqual(next_version("0.4.2", ["docs: a"]), "0.4.2")


class TestReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "feat: add export",
        "Update README",
        "feat(api)!: rename endpoint\n\nBREAKING CHANGE: clients must use /v2",
        "fix: crash on empty file",
        "feat(cli): add --json",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- **api:** rename endpoint\n"
            "  - clients must use /v2\n\n"
            "### Features\n\n"
            "- add export\n"
            "- **cli:** add --json\n\n"
            "### Bug Fixes\n\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- **deps:** bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.3.0", self.COMMITS)
        self.assertEqual(version, "0.4.0")
        self.assertTrue(notes.startswith("## 0.4.0\n\n### Breaking Changes\n"))


if __name__ == "__main__":
    unittest.main()
