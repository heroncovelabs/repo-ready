import unittest

from repo_ready.changelog_builder_d25o6b_144 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(
                type="fix", scope=None, subject="handle empty input", breaking=False
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support unicode\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support unicode")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_footer_with_continuation(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `env` key was removed\n"
            "  in favour of `environment`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `env` key was removed in favour of `environment`.",
        )

    def test_breaking_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output changed")

    def test_breaking_text_in_body_is_not_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nWe mention a BREAKING CHANGE: here.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "chore!: c"]), "major")
        self.assertEqual(bump_level(["fix: a", "feat(x): b"]), "minor")
        self.assertEqual(bump_level(["perf: a", "docs: b"]), "patch")
        self.assertIsNone(bump_level(["docs: a", "Merge branch main"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(
            next_version("v1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )
        self.assertEqual(next_version("1.2.3", ["chore: tidy", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat!: redesign"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.1", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["fix: patch"]), "0.4.2")
        self.assertEqual(next_version("0.0.3", ["feat(api)!: break"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat: add json output",
        "feat(api)!: remove v1 routes",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now error",
        "feat(cli): add --quiet flag",
    ]

    def test_grouped_markdown(self) -> None:
        expected = (
            "## 1.0.0 - 2026-12-26\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file — empty files now error\n"
            "- **api:** remove v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- add json output\n"
            "- **cli:** add --quiet flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **readme:** clarify install (docs)\n"
        )
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS, date="2026-12-26"), expected
        )

    def test_output_is_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.4.2", ["fix: a"]),
            "## 0.4.2\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(render_release_notes("0.4.2", []), "## 0.4.2\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
