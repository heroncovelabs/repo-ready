import unittest

from repo_ready.changelog_builder_d25o3_068 import (
    BUMP_MAJOR,
    BUMP_MINOR,
    BUMP_NONE,
    BUMP_PATCH,
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `path` option was removed\n"
            "use `paths` instead\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `path` option was removed use `paths` instead")

    def test_breaking_footer_hyphen_form(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y changed")

    def test_breaking_mention_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level([]), BUMP_NONE)
        self.assertEqual(bump_level([parse_commit("chore: tidy"), None]), BUMP_NONE)
        self.assertEqual(bump_level([parse_commit("perf: faster")]), BUMP_PATCH)
        self.assertEqual(bump_level([parse_commit("fix: a"), parse_commit("feat: b")]), BUMP_MINOR)
        self.assertEqual(bump_level([parse_commit("feat: b"), parse_commit("fix!: a")]), BUMP_MAJOR)

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat(api)!: reshape"]), "0.1.0")
        self.assertEqual(next_version("0.4.2", ["chore: tidy"]), "0.4.2")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", ""):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: rename endpoints",
        "feat: add export",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "docs: clarify usage",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- empty files now raise\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore(deps): bump lib\n"
            "- docs: clarify usage\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02"), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.MESSAGES)
        backward = render_release_notes("1.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_combines_version_and_notes(self) -> None:
        release = build_release("0.4.0", ["feat(ui): dark mode", "Fix typo"])
        self.assertEqual(release.version, "0.4.1")
        self.assertEqual(release.bump, BUMP_MINOR)
        self.assertEqual(
            release.notes,
            "## 0.4.1\n\n### Features\n\n- **ui:** dark mode\n\n### Other Changes\n\n- Fix typo\n",
        )


if __name__ == "__main__":
    unittest.main()
