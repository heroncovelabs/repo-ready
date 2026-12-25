import unittest

from repo_ready.changelog_builder_d25o5_068 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: add flag").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key\n"
            "is now required.\n"
            "Reviewed-by: someone\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now required.")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_change_in_subject_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(type=None, scope=None, subject="Merge branch 'main'"))
        self.assertFalse(commit.conventional)

    def test_missing_space_or_subject_is_non_conventional(self) -> None:
        self.assertIsNone(parse_commit("feat:no space").type)
        self.assertIsNone(parse_commit("feat: ").type)
        self.assertIsNone(parse_commit("feat(): empty scope").type)

    def test_empty_message(self) -> None:
        self.assertEqual(parse_commit("  \n"), Commit(type=None, scope=None, subject=""))


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "docs: b"]), "1.2.4")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(cli): b"]), "1.3.0")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["feat!: a", "fix: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: a", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Update stuff",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "refactor(api)!: drop v1 endpoints",
        "fix: typo\n\nBREAKING CHANGE: renamed output field",
        "chore: bump deps",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 1.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- typo — renamed output field\n"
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
            "- Update stuff\n"
            "- **chore:** bump deps\n"
            "- **docs(readme):** clarify install\n"
        )
        self.assertEqual(render_release_notes("1.0.0", self.MESSAGES, "2026-01-02"), expected)

    def test_output_is_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.MESSAGES),
            render_release_notes("1.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "\n"]), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_returns_version_and_notes(self) -> None:
        version, notes = build_release("0.4.0", iter(["feat(core): a", "fix: b"]), "2026-12-25")
        self.assertEqual(version, "0.4.1")
        self.assertTrue(notes.startswith("## 0.4.1 (2026-12-25)\n"))
        self.assertIn("- **core:** a", notes)
        self.assertIn("- b", notes)


if __name__ == "__main__":
    unittest.main()
