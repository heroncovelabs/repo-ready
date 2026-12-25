import unittest

from repo_ready.changelog_builder_d25o4_008 import (
    ConventionalCommit,
    bump_level,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.is_conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertEqual(commit.body, "Longer body.")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n\n"
            "Explain the change.\n\n"
            "BREAKING CHANGE: the `env` key is now\n"
            "required in every profile\n"
            "Refs: #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "the `env` key is now required in every profile")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output order changed")

    def test_footer_text_in_body_is_not_breaking(self) -> None:
        commit = parse_commit("docs: mention breaking change: policy")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.is_conventional)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


def _commits(*messages: str) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(_commits("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(_commits("fix: a", "chore: b")), "patch")
        self.assertEqual(bump_level(_commits("fix: a", "chore!: b")), "major")
        self.assertIsNone(bump_level(_commits("docs: a", "Update README")))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _commits("feat: b", "fix: c\n\nBREAKING CHANGE: x")), "2.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat!: redo api")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: a\n\nBREAKING CHANGE: b")), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _commits("fix: a")), "0.0.2")

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("2.0.0", _commits("docs: a", "Update README")), "2.0.0")
        self.assertEqual(next_version("2.0.0", []), "2.0.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", _commits("feat: a")), "v1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix: crash on empty file",
        "feat(api)!: remove legacy route",
        "perf: faster scan\n\nBREAKING CHANGE: cache format changed",
    ]

    EXPECTED = (
        "## 1.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- cache format changed\n"
        "- **api:** remove legacy route\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- **deps:** chore: bump lib\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", _commits(*self.MESSAGES), date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", _commits("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.3.1", ["fix: a", "feat(core)!: b"])
        self.assertEqual(release.version, "0.4.0")
        self.assertEqual(release.bump, "minor")
        self.assertTrue(release.notes.startswith("## 0.4.0\n\n### Breaking Changes\n\n- **core:** b\n"))

    def test_build_release_without_changes(self) -> None:
        release = build_release("1.4.0", ["docs: typo"])
        self.assertEqual(release.version, "1.4.0")
        self.assertIsNone(release.bump)


if __name__ == "__main__":
    unittest.main()
