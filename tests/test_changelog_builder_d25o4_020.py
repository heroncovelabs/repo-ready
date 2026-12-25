import unittest

from repo_ready.changelog_builder_d25o4_020 import (
    ConventionalCommit,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support unicode\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support unicode")
        self.assertFalse(commit.breaking)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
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
            "  instead of INI.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML instead of INI.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_breaking_text_in_body_is_not_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "Merge branch 'main'", "fix:missing space", "(scope): no type", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Update stuff")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(determine_bump(["fix: a", "feat: b"]), "minor")
        self.assertEqual(determine_bump(["perf: a"]), "patch")
        self.assertEqual(determine_bump(["fix: a", "chore!: b"]), "major")
        self.assertIsNone(determine_bump(["docs: a", "Update README"]))
        self.assertIsNone(determine_bump([]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(cli): b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge branch 'x'"]), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["chore: a"]), "0.4.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(parser): handle tabs",
        "Update README",
        "feat: add export",
        "feat(api)!: remove legacy route",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-25)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore(deps): bump lib\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
