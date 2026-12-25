import unittest

from repo_ready.changelog_builder_d24e1_314 import (
    ConventionalCommit,
    build_changelog,
    next_version,
    parse_commit,
    release_bump,
    render_release_notes,
)


def _commits(*messages: str) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `env` key is removed\n"
            "  and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `env` key is removed and must be migrated.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: behaviour changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "behaviour changed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_breaking_text_in_header_only_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "Merge branch 'main'", "(x): y"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Tweak things\n\nBREAKING CHANGE: oops")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Tweak things")


class TestNextVersion(unittest.TestCase):
    def test_release_bump(self) -> None:
        self.assertIsNone(release_bump(_commits("docs: a", "Random")))
        self.assertEqual(release_bump(_commits("fix: a", "perf: b")), "patch")
        self.assertEqual(release_bump(_commits("fix: a", "feat: b")), "minor")
        self.assertEqual(release_bump(_commits("feat: a", "chore!: b")), "major")

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat(ui): b")), "1.3.0")
        self.assertEqual(next_version("v1.2.3", _commits("feat: a\n\nBREAKING CHANGE: b")), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("docs: a", "Update README")), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat!: rework")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: a\n\nBREAKING CHANGE: b")), "0.5.0")
        self.assertEqual(next_version("0.0.3", _commits("feat(api)!: rework")), "0.1.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: a")), "0.4.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(cli): crash on empty args",
        "Update README",
        "feat(api)!: remove legacy route",
        "feat: add export",
        "fix: typo in output",
        "feat(auth): add tokens\n\nBREAKING CHANGE: sessions are invalidated",
        "feat(api): add pagination",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** remove legacy route\n"
        "- **auth:** add tokens — sessions are invalidated\n"
        "\n"
        "### Features\n"
        "\n"
        "- add export\n"
        "- **api:** add pagination\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- typo in output\n"
        "- **cli:** crash on empty args\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- **chore(deps):** bump lib\n"
    )

    def test_grouped_and_ordered(self) -> None:
        version, notes = build_changelog("1.4.0", self.MESSAGES, date="2026-01-02")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_independent_of_commit_order(self) -> None:
        _, notes = build_changelog("1.4.0", reversed(self.MESSAGES), date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _commits("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
