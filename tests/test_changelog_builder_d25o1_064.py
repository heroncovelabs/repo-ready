import unittest

from repo_ready.changelog_builder_d25o1_064 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `env` key is removed\n"
            "and must be migrated.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `env` key is removed and must be migrated.")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_breaking_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0] if message else "")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertIsNone(commit.type)
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertIsNone(bump_level(["docs: typo", "Update README"]))
        self.assertEqual(bump_level(["docs: typo", "fix: bug"]), PATCH)
        self.assertEqual(bump_level(["perf: faster"]), PATCH)
        self.assertEqual(bump_level(["fix: bug", "feat: thing"]), MINOR)
        self.assertEqual(bump_level(["feat: thing", "chore!: drop py3.8"]), MAJOR)
        self.assertEqual(bump_level(["fix: x\n\nBREAKING CHANGE: y"]), MAJOR)

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: bug"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: thing"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: thing"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["fix: bug"]), "1.2.4")

    def test_no_bump_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: tidy", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: thing"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: thing"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat!: thing"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: bug"])


class TestReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(api)!: drop v1 endpoints",
        "feat(config): new format\n\nBREAKING CHANGE: `env` key removed",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **api:** drop v1 endpoints\n"
        "- **config:** new format: `env` key removed\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- bump deps\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: bug"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- bug\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit(message) for message in self.COMMITS]
        self.assertEqual(render_release_notes("2.0.0", commits), self.EXPECTED)


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("1.4.0", TestReleaseNotes.COMMITS)
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.bump, MAJOR)
        self.assertEqual(release.notes, TestReleaseNotes.EXPECTED)

    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.3.1", ["feat: thing", "fix(io)!: rename option"])
        self.assertEqual(release.version, "0.4.0")
        self.assertTrue(release.notes.startswith("## 0.4.0\n\n### Breaking Changes\n"))


if __name__ == "__main__":
    unittest.main()
