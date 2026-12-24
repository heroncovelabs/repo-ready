import unittest

from repo_ready.changelog_builder_d24a6_177 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support nested lists")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested lists")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text explaining the change.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `config.ini` file is no longer read;\n"
            "  use `config.toml` instead.\n"
            "Refs #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("the `config.ini` file is no longer read; use `config.toml` instead.",),
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output order changed",))

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a real footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_keeps_first_line_only(self) -> None:
        commit = parse_commit("Initial import\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(subject="Initial import"))


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: rewrite"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: x\n\nBREAKING CHANGE: removed flag", "feat: y"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(ui): b"]), "1.5.0")

    def test_fix_and_perf_bump_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: faster"]), "1.4.3")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: typo", "chore(deps): bump", "Update README"]
        self.assertIsNone(bump_level(commits))
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat!: break"]), "0.4.0")
        footer = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("0.3.7", [footer]), "0.4.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat: new"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: bug"]), "0.3.8")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        commits = [Commit(subject="new", type="feat")]
        self.assertEqual(next_version("v2.0.0", commits), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "feat(api): add pagination",
        "Merge pull request #7",
        "feat: dark mode",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "refactor(core)!: remove legacy loader",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now raise\n"
            "- **core:** remove legacy loader\n"
            "\n"
            "### Features\n"
            "\n"
            "- dark mode\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- update guide\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-12-24"), expected
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: one"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
