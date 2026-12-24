import unittest

from repo_ready.changelog_builder_m23_d02 import (
    ConventionalCommit,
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
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased_and_empty_scope_dropped(self) -> None:
        commit = parse_commit("Feat(): add thing")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "Reviewed-by: Sam\n"
            "BREAKING CHANGE: the `extends` key is\n"
            "  no longer supported\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `extends` key is no longer supported"
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output differs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output differs")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: maybe")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "fix:missing space",
            "feat(scope: unclosed",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_footer_ignored(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["fix: a"]), "patch")
        self.assertEqual(bump_level(["feat: b", "chore!: c"]), "major")
        self.assertIsNone(bump_level(["docs: a", "random message"]))
        self.assertIsNone(bump_level([]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["refactor!: a"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat: add export",
        "feat(api)!: rename endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now rejected",
        "feat(cli): add --json flag",
        "fix: typo in help",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 1.0.0 (2026-12-24)\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now rejected\n"
            "- **api:** rename endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo in help\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- chore(deps): bump lib\n"
        )
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS, date="2026-12-24"), expected
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: only fix"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- only fix\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
