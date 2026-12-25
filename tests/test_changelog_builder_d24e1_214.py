import unittest

from repo_ready.changelog_builder_d24e1_214 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit, ConventionalCommit("feat", "parser", "support arrays", False))

    def test_type_is_lowercased(self) -> None:
        commit = parse_commit("Feat(UI): add button")
        self.assertIsNotNone(commit)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "UI")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(
            commit, ConventionalCommit("refactor", "api", "drop v1 endpoints", True)
        )

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Body text.\n\n"
            "BREAKING CHANGE: config keys are now\n"
            "case sensitive\n"
            "Refs: #12"
        )
        self.assertIsNotNone(commit)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config keys are now case sensitive")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertIsNotNone(commit)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_breaking_text_in_subject_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertIsNotNone(commit)
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): ",
            "(scope): no type",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Update README"]), "1.2.3")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: bug", "perf: faster"]), "1.2.4")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: bug", "feat(cli): flag"]), "1.3.0")

    def test_breaking_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("v1.2.3", ["chore: deps\n\nBREAKING CHANGE: needs py3.11"]),
            "2.0.0",
        )

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: rework api"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_pre_1_0_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_non_conventional_commits_ignored(self) -> None:
        self.assertEqual(next_version("0.1.0", ["Fix the thing"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "fix(parser): handle tabs",
        "Update README",
        "feat: add export command",
        "docs(readme): clarify install",
        "feat(api)!: remove legacy endpoint",
        "perf: cache lookups",
        "refactor: tidy\n\nBREAKING CHANGE: Config.load is now async",
        "feat(cli): add --json",
    ]

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy endpoint\n"
            "- Config.load is now async\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export command\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "- cache lookups\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- docs(readme): clarify install\n",
        )

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.MESSAGES)
        self.assertEqual(first, render_release_notes("1.0.0", list(self.MESSAGES)))

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: bug"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- bug\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_pre_1_0_release(self) -> None:
        version, notes = build_release(
            "0.3.1", iter(["feat(core)!: new storage format", "fix: leak"])
        )
        self.assertEqual(version, "0.4.0")
        self.assertTrue(notes.startswith("## 0.4.0\n\n### Breaking Changes\n"))
        self.assertIn("- **core:** new storage format\n", notes)
        self.assertIn("### Bug Fixes\n\n- leak\n", notes)


if __name__ == "__main__":
    unittest.main()
