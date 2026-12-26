import unittest

from repo_ready.changelog_builder_d26o8a_196 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(api): add search endpoint")
        self.assertEqual(commit, Commit(type="feat", scope="api", subject="add search endpoint"))
        self.assertTrue(commit.conventional)

    def test_unscoped_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual((commit.type, commit.scope, commit.breaking), ("fix", None, False))
        self.assertEqual(commit.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop legacy config")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new auth flow\n\nLonger body text.\n\n"
            "BREAKING CHANGE: tokens issued before\nthis release are rejected\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "tokens issued before this release are rejected")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: thing").type, "feat")

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "feat:no space", "fix(): empty scope", "", "WIP\n\nBREAKING CHANGE: x"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertIsNone(commit.scope)
        self.assertEqual(parse_commit("  Update README  \n\nbody").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["fix: a", "perf: b"]), "patch")
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), "major")
        self.assertIsNone(bump_level(["docs: a", "Update README"]))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(ui): b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.0.0", ["chore: tidy", "Merge pull request #1"]), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json flag",
        "chore: bump deps",
        "feat(api)!: remove v1 routes",
        "fix: crash on start\n\nBREAKING CHANGE: config file renamed",
        "feat: dark mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- crash on start\n"
            "  - config file renamed\n"
            "- **api:** remove v1 routes\n\n"
            "### Features\n\n"
            "- dark mode\n"
            "- **cli:** add --json flag\n\n"
            "### Bug Fixes\n\n"
            "- **parser:** handle tabs\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
