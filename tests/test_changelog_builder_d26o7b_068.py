import unittest

from repo_ready.changelog_builder_d26o7b_068 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config files must be\n"
            "rewritten in TOML.\n"
            "Reviewed-by: Alice"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must be rewritten in TOML."
        )

    def test_breaking_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: b"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["chore: x\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_no_releasable_commits(self) -> None:
        commits = ["docs: typo", "chore(ci): bump", "Merge branch 'main'"]
        self.assertEqual(next_version("v2.0.1", commits), "2.0.1")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "Bump dependencies",
        "feat: add export",
        "feat(api)!: remove legacy endpoint\n\nBREAKING CHANGE: use /v2 instead",
        "fix: off-by-one",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy endpoint — use /v2 instead\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- off-by-one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update guide\n"
            "- Bump dependencies\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-12-26"), expected
        )

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.COMMITS)
        self.assertEqual(first, render_release_notes("1.0.0", list(self.COMMITS)))

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []), "## 0.1.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
