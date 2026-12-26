import unittest

from repo_ready.changelog_builder_d26o8a_156 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "BREAKING CHANGE: the old format is no longer\n"
            "read at all.\n"
            "Refs #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the old format is no longer read at all.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_breaking_footer_must_start_line(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:no space", "feat(): empty scope", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_determine_bump_picks_most_significant(self) -> None:
        self.assertEqual(determine_bump(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(determine_bump(["fix: a"]), PATCH)
        self.assertEqual(determine_bump(["fix: a\n\nBREAKING CHANGE: b"]), MAJOR)
        self.assertIsNone(determine_bump(["docs: a", "Update README"]))
        self.assertIsNone(determine_bump([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")

    def test_invalid_base_version_rejected(self) -> None:
        for version in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(parser): handle tabs",
        "docs: clarify usage",
        "feat(cli): add --json flag",
        "feat: support globs",
        "refactor(api)!: drop v1 endpoints",
        "fix: tweak output\n\nBREAKING CHANGE: lines are now sorted",
        "chore(deps): bump tooling",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- tweak output (lines are now sorted)\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- support globs\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore(deps): bump tooling\n"
            "- docs: clarify usage\n"
            "- Update README\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_combines_version_and_notes(self) -> None:
        release = build_release("0.4.0", iter(["feat(cli): add flag", "fix: bug"]))
        self.assertEqual(release.version, "0.4.1")
        self.assertEqual(release.bump, MINOR)
        self.assertTrue(release.notes.startswith("## 0.4.1\n"))
        self.assertIn("- **cli:** add flag", release.notes)
        self.assertIn("- bug", release.notes)

    def test_no_bump(self) -> None:
        release = build_release("1.0.0", ["docs: a"])
        self.assertEqual(release.version, "1.0.0")
        self.assertIsNone(release.bump)


if __name__ == "__main__":
    unittest.main()
