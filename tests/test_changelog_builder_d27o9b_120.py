import unittest

from repo_ready.changelog_builder_d27o9b_120 import (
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
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text explaining the change.\n"
            "\n"
            "BREAKING CHANGE: the old YAML keys are no longer read\n"
            "and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the old YAML keys are no longer read and must be migrated.",
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: rejects nulls")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "rejects nulls")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: note\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        messages = (
            "Merge branch 'main'",
            "feat:missing space",
            "fix(): empty scope",
            "",
        )
        for message in messages:
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_no_releasable_changes_keeps_version(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: typo", "Merge branch"]), "1.2.3"
        )
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertIsNone(bump_level(["chore: deps"]))

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: rework"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "feat: add --json flag",
        "Merge pull request #7",
        "feat(api)!: remove legacy endpoint",
        "fix: crash\n\nBREAKING CHANGE: config path moved",
        "feat(parser): support arrays",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy endpoint\n"
            "- crash\n"
            "  - config path moved\n"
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
            "- **docs(readme):** clarify install\n"
            "- Merge pull request #7\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-01-02"), expected
        )

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.COMMITS)
        second = render_release_notes("1.0.0", [parse_commit(c) for c in self.COMMITS])
        self.assertEqual(first, second)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(render_release_notes("1.0.1", []), "## 1.0.1\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", ["feat(ui): dark mode"])
        self.assertEqual(version, "0.10.0")
        self.assertEqual(notes, "## 0.10.0\n\n### Features\n\n- **ui:** dark mode\n")


if __name__ == "__main__":
    unittest.main()
