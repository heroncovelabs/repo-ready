import unittest

from repo_ready.changelog_builder_d27o9b_096 import (
    build_changelog,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `env` key was removed\n"
            "and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `env` key was removed and must be migrated."
        )
        self.assertIn("Rewrites the loader.", commit.body)

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev\n\nBREAKING CHANGE: no")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.subject, "Merge branch 'main' into dev")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:typo").conventional)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: c"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["docs: d\n\nBREAKING CHANGE: e"]), "0.5.0"
        )
        self.assertEqual(bump_level("0.4.1", ["feat!: c"]), "minor")

    def test_no_release_commits_keep_version(self) -> None:
        commits = ["docs: readme", "chore(ci): bump", "Update stuff"]
        self.assertIsNone(bump_level("1.0.0", commits))
        self.assertEqual(next_version("v1.0.0", commits), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.assertRaises(ValueError, msg=bad):
                next_version(bad, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "refactor(api)!: rename endpoints\n\nBREAKING CHANGE: /v1 is gone",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "  - /v1 is gone\n"
            "\n"
            "### Features\n"
            "\n"
            "- **parser:** support arrays\n"
            "- add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- chore: tidy\n"
            "- Merge pull request #7\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-01-02"), expected
        )

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.COMMITS)
        self.assertEqual(first, render_release_notes("1.0.0", list(self.COMMITS)))

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


class TestBuildChangelog(unittest.TestCase):
    def test_build(self) -> None:
        result = build_changelog("0.9.0", ["feat(ui): dark mode", "fix: crash"])
        self.assertEqual(result["version"], "0.9.1")
        self.assertEqual(result["bump"], "patch")
        self.assertTrue(result["notes"].startswith("## 0.9.1\n\n### Features\n"))


if __name__ == "__main__":
    unittest.main()
