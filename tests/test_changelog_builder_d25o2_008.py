import unittest

from repo_ready.changelog_builder_d25o2_008 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_type_and_subject(self) -> None:
        commit = parse_commit("feat: add export command")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add export command")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Fix(parser): handle empty input\n\nDetails here.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertEqual(commit.body, "Details here.")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the YAML config is no longer read;\n"
            "use TOML instead.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the YAML config is no longer read; use TOML instead."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "feat add thing", "fix(: oops", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")

    def test_footer_ignored_for_non_conventional(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class NextVersionTest(unittest.TestCase):
    def commits(self, *messages: str) -> list[Commit]:
        return [parse_commit(message) for message in messages]

    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(self.commits("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(self.commits("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(self.commits("feat: a", "fix!: b")), "major")
        self.assertIsNone(bump_level(self.commits("docs: a", "random")))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", self.commits("feat: a")), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", self.commits("chore: x\n\nBREAKING CHANGE: y")), "2.0.0"
        )
        self.assertEqual(next_version("v1.2.3", self.commits("feat: a")), "v1.3.0")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.4.1", self.commits("fix: a")), "0.4.2")
        self.assertEqual(next_version("0.4.1", self.commits("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.1", self.commits("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.0.3", self.commits("fix: a\n\nBREAKING CHANGE: b")), "0.1.0"
        )

    def test_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("1.0.0", self.commits("docs: a", "wip")), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = [
        "docs(readme): fix typo",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat: add export",
        "feat(api)!: rename endpoints\n\nBREAKING CHANGE: /v1 paths removed",
        "fix: crash on empty file",
        "feat(cli): add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes(
            "2.0.0", [parse_commit(m) for m in self.MESSAGES], date="2026-01-31"
        )
        expected = (
            "## 2.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "  - /v1 paths removed\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- docs(readme): fix typo\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_order(self) -> None:
        commits = [parse_commit(m) for m in self.MESSAGES]
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            render_release_notes("2.0.0", list(reversed(commits))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(
            render_release_notes("1.0.1", []), "## 1.0.1\n\n_No notable changes._\n"
        )


class BuildReleaseTest(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.4.0", ["feat(core): add cache", "chore: bump deps"])
        self.assertEqual(release.version, "0.5.0")
        self.assertTrue(release.notes.startswith("## 0.5.0\n"))
        self.assertIn("- **core:** add cache", release.notes)
        self.assertIn("- chore: bump deps", release.notes)


if __name__ == "__main__":
    unittest.main()
