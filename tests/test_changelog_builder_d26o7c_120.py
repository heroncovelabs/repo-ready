import unittest

from repo_ready.changelog_builder_d26o7c_120 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("feat: add login page")
        self.assertEqual(commit, Commit(type="feat", scope=None, subject="add login page"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Fix(parser): handle empty input\n\nLonger body text.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n\n"
            "Reworks config parsing.\n\n"
            "BREAKING CHANGE: the `env` key is now\n"
            "required in every profile.\n"
            "Refs: #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `env` key is now required in every profile."
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tighten auth\n\nBREAKING-CHANGE: tokens expire sooner")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "tokens expire sooner")

    def test_breaking_text_in_body_is_not_footer(self) -> None:
        commit = parse_commit("docs: explain policy\n\nWe avoid any BREAKING CHANGE: here.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "feat:missing space", "fix(): ", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message.strip())
                self.assertFalse(commit.breaking)

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_blank_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def commits(self, *messages: str) -> list[Commit]:
        return [parse_commit(message) for message in messages]

    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(self.commits("docs: readme", "Merge stuff")))
        self.assertEqual(bump_level(self.commits("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(self.commits("fix: a", "feat: b", "fix: c")), "minor")
        self.assertEqual(bump_level(self.commits("feat: a", "chore!: b")), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", self.commits("feat: a")), "1.3.0")
        self.assertEqual(next_version("v1.2.3", self.commits("feat!: a")), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", self.commits("fix: a\n\nBREAKING CHANGE: b")), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("chore: deps", "WIP")), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", self.commits("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", self.commits("fix: a\n\nBREAKING CHANGE: b")), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", self.commits("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", self.commits("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", self.commits("docs: a")), "0.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs(readme): document flags",
        "fix(cli): exit code on error",
        "feat(api): add search endpoint",
        "Merge pull request #7",
        "feat: dark mode",
        "fix: crash on startup\n\nBREAKING CHANGE: config file renamed",
        "feat(auth)!: require tokens",
    ]

    def test_grouped_and_ordered(self) -> None:
        release = build_release("1.4.0", self.MESSAGES)
        self.assertEqual(release.version, "2.0.0")
        expected = "\n".join(
            [
                "## 2.0.0",
                "",
                "### Breaking Changes",
                "",
                "- crash on startup — config file renamed",
                "- **auth:** require tokens",
                "",
                "### Features",
                "",
                "- dark mode",
                "- **api:** add search endpoint",
                "",
                "### Bug Fixes",
                "",
                "- **cli:** exit code on error",
                "",
                "### Other Changes",
                "",
                "- Merge pull request #7",
                "- docs(readme): document flags",
                "",
            ]
        )
        self.assertEqual(release.notes, expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = build_release("1.4.0", self.MESSAGES)
        backward = build_release("1.4.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: typo")])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- typo\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")


if __name__ == "__main__":
    unittest.main()
