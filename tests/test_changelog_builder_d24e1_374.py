import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d24e1_374 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(commit, ConventionalCommit(type="feat", scope=None, subject="add login"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nLonger body text.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased_and_empty_scope_dropped(self) -> None:
        commit = parse_commit("FEAT(): shout")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(config): new loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "required in every config file\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now required in every config file")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_footer_text_inside_body_sentence_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain\n\nThis is not a BREAKING CHANGE: really.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "feat:missing space", "feat add login", "(scope): x", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'main'\n\nbody").subject, "Merge branch 'main'")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("feat: x").subject = "y"  # type: ignore[misc]


class TestVersions(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "x.y.z", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level([]))
        self.assertIsNone(bump_level(["docs: readme", "chore: deps", "Merge branch"]))
        self.assertEqual(bump_level(["fix: a", "perf: b"]), PATCH)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(bump_level(["feat: b", "chore!: drop py3.8"]), MAJOR)

    def test_next_version_post_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(cli): b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: a"]), "2.0.0")

    def test_next_version_without_releasable_commits_is_unchanged(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge pull request #1"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_next_version_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.0", ["fix: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.3", ["feat(core)!: a"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle empty input",
        "feat(cli): add --json flag",
        "Merge branch 'main'",
        "feat: add login",
        "fix!: change exit codes",
        "feat(api): new loader\n\nBREAKING CHANGE: config key renamed",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- change exit codes\n"
        "- **api:** new loader\n"
        "  - config key renamed\n"
        "\n"
        "### Features\n"
        "\n"
        "- add login\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **parser:** handle empty input\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Merge branch 'main'\n"
        "- bump deps\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), self.EXPECTED)

    def test_deterministic_regardless_of_commit_order(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", list(reversed(self.COMMITS))), self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
