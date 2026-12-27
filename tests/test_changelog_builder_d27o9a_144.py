import unittest

from repo_ready.changelog_builder_d27o9a_144 import (
    BUMP_MAJOR,
    BUMP_MINOR,
    BUMP_NONE,
    BUMP_PATCH,
    ConventionalCommit,
    Release,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input", breaking=False),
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
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n\n"
            "Body paragraph.\n\n"
            "BREAKING CHANGE: the `paths` key is now required\n"
            "and must be a list.\n\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now required and must be a list.")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: footers").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)


class TestVersioning(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_parse_version_rejects_invalid(self) -> None:
        for text in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_bump_level(self) -> None:
        self.assertEqual(bump_level([]), BUMP_NONE)
        self.assertEqual(bump_level(["docs: typo", "Update README"]), BUMP_NONE)
        self.assertEqual(bump_level(["perf: faster"]), BUMP_PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), BUMP_MINOR)
        self.assertEqual(bump_level(["fix: a", "chore!: drop py3.8"]), BUMP_MAJOR)

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING CHANGE: gone"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["chore: deps", "Update README"]), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["docs: a"]), "0.4.2")


NOTES_COMMITS = [
    "fix(cli): exit code on failure",
    "Update README",
    "feat: add --json flag",
    "docs(readme): usage section",
    "feat(api)!: rename endpoints",
    "fix: off-by-one in pager\n\nBREAKING CHANGE: page numbers start at 1",
    "feat(api): pagination",
]

EXPECTED_NOTES = """## 2.0.0

### Breaking Changes

- page numbers start at 1
- **api:** rename endpoints

### Features

- add --json flag
- **api:** pagination

### Bug Fixes

- **cli:** exit code on failure

### Other Changes

- Update README
- **readme:** docs: usage section
"""


class TestReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", NOTES_COMMITS), EXPECTED_NOTES)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", list(reversed(NOTES_COMMITS))),
            EXPECTED_NOTES,
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("v1.9.0", NOTES_COMMITS)
        self.assertEqual(
            release,
            Release(previous_version="1.9.0", version="2.0.0", bump=BUMP_MAJOR, notes=EXPECTED_NOTES),
        )

    def test_build_release_pre_1_0_reports_effective_bump(self) -> None:
        release = build_release("0.3.1", ["feat(cli): new flag"])
        self.assertEqual(release.version, "0.3.2")
        self.assertEqual(release.bump, BUMP_PATCH)
        self.assertTrue(release.notes.startswith("## 0.3.2\n"))


if __name__ == "__main__":
    unittest.main()
