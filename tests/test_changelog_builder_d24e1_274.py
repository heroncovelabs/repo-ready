import unittest

from repo_ready.changelog_builder_d24e1_274 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def parse_all(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Reworks loading.\n\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "Refs: #12"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y is gone")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y is gone")

    def test_footer_in_header_position_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: mention BREAKING CHANGE: wording")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_footer_is_ignored(self) -> None:
        commit = parse_commit("Big rewrite\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(parse_all("fix: a", "docs: b")), PATCH)
        self.assertEqual(bump_level(parse_all("fix: a", "feat: b")), MINOR)
        self.assertEqual(bump_level(parse_all("feat: a", "fix!: b")), MAJOR)
        self.assertIsNone(bump_level(parse_all("chore: a", "Update README")))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", parse_all("feat: a")), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", parse_all("fix: a\n\nBREAKING CHANGE: b")),
            "2.0.0",
        )

    def test_pre_1_0_versions_shift_down(self) -> None:
        self.assertEqual(next_version("0.4.2", parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", parse_all("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", parse_all("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.0.9", parse_all("fix: a\n\nBREAKING CHANGE: b")),
            "0.1.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = parse_all("docs: a", "Update README")
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "Update README",
        "fix(cli): exit code on error",
        "docs: clarify install",
        "feat(parser): support arrays",
        "feat!: drop Python 3.10",
        "fix: crash\n\nBREAKING CHANGE: errors now raise",
        "feat: add --json flag",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes(
            "2.0.0", parse_all(*self.MESSAGES), date="2026-12-25"
        )
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-25\n\n"
            "### Breaking Changes\n\n"
            "- drop Python 3.10\n"
            "- errors now raise\n\n"
            "### Features\n\n"
            "- **parser:** support arrays\n"
            "- add --json flag\n\n"
            "### Bug Fixes\n\n"
            "- **cli:** exit code on error\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- clarify install (docs)\n",
        )

    def test_is_deterministic(self) -> None:
        commits = parse_all(*self.MESSAGES)
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            render_release_notes("2.0.0", list(commits)),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n"
        )


class TestBuildRelease(unittest.TestCase):
    def test_builds_version_and_notes(self) -> None:
        release = build_release(
            "0.3.1", ["feat(api): add search", "Tidy imports"]
        )
        self.assertEqual(release.version, "0.3.2")
        self.assertEqual(
            release.notes,
            "## 0.3.2\n\n"
            "### Features\n\n"
            "- **api:** add search\n\n"
            "### Other Changes\n\n"
            "- Tidy imports\n",
        )


if __name__ == "__main__":
    unittest.main()
