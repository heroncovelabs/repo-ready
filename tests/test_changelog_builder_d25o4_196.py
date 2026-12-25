import unittest

from repo_ready.changelog_builder_d25o4_196 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --json flag\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Refs: #12\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must be TOML instead of INI."
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("v1.2.3", _commits("feat!: c")), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", _commits("fix: a\n\nBREAKING CHANGE: gone")), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = _commits("docs: typo", "chore(deps): bump", "Update README")
        self.assertIsNone(determine_bump(commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat(api)!: redo")), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", _commits("fix: a\n\nBREAKING CHANGE: gone")), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _commits("fix: a")), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        commits = _commits(
            "chore: tidy",
            "fix(parser): handle tabs",
            "Update README",
            "feat(cli): add --json flag",
            "feat: new loader\n\nBREAKING CHANGE: config must be TOML",
            "refactor(api)!: drop v1 endpoints",
            "feat: colour output",
        )
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- config must be TOML\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: tidy\n"
            "- Update README\n"
        )
        notes = render_release_notes("2.0.0", commits, date="2026-01-02")
        self.assertEqual(notes, expected)
        self.assertEqual(render_release_notes("2.0.0", commits, date="2026-01-02"), notes)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        notes = render_release_notes("1.0.0", _commits(""))
        self.assertEqual(notes, "## 1.0.0\n\n_No notable changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        result = build_release("0.9.0", ["feat(ui)!: new layout", "fix: crash"])
        self.assertEqual(result["previous_version"], "0.9.0")
        self.assertEqual(result["version"], "0.10.0")
        self.assertEqual(
            result["notes"],
            "## 0.10.0\n\n### Breaking Changes\n\n- **ui:** new layout\n\n"
            "### Bug Fixes\n\n- crash\n",
        )


if __name__ == "__main__":
    unittest.main()
