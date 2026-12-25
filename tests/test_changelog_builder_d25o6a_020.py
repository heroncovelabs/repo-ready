import unittest

from repo_ready.changelog_builder_d25o6a_020 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.is_conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Rewrites the loader.\n\n"
            "BREAKING CHANGE: `extends` key is no longer\n"
            "supported in config files\n"
            "Refs: #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "`extends` key is no longer supported in config files",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output format changed")

    def test_footer_requires_blank_line_after_header(self) -> None:
        commit = parse_commit("fix: tweak\nBREAKING CHANGE: not a footer")
        self.assertFalse(commit.breaking)

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): \n",
            "Merge branch 'main' into dev",
            "fix(scope: unbalanced",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.is_conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip().splitlines()[0])

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["refactor!: a"]), "0.1.0")

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP", "chore: b"]), "1.2.3")
        self.assertEqual(next_version("0.3.0", []), "0.3.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.0", ["fix: a"]), "2.0.1")

    def test_accepts_parsed_commits(self) -> None:
        commit = ConventionalCommit(type="feat", scope=None, subject="x")
        self.assertEqual(next_version("1.0.0", [commit]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "refactor(api)!: drop v1 endpoints",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-12-25\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- empty files now raise\n"
        "- **api:** drop v1 endpoints\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- **deps:** chore: bump lib\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_independent_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )

    def test_build_release(self) -> None:
        version, notes = build_release("1.4.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_build_release_pre_1_0(self) -> None:
        version, notes = build_release("0.9.1", ["feat(ui): dark mode"])
        self.assertEqual(version, "0.9.2")
        self.assertEqual(notes, "## 0.9.2\n\n### Features\n\n- **ui:** dark mode\n")


if __name__ == "__main__":
    unittest.main()
