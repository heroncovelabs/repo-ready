import unittest

from repo_ready.changelog_builder_d26o7a_096 import (
    bump_level,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): add array support")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "add array support")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_unscoped_commit_normalizes_type(self) -> None:
        commit = parse_commit("Fix: handle empty input\n\nlonger body text")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must now be TOML\n"
            "  instead of INI.\n"
            "Reviewed-by: someone\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must now be TOML instead of INI."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat:missing space", "feat(): ", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.type, "")
        merge = parse_commit("Merge branch 'x'\n\nbody")
        self.assertEqual(merge.subject, "Merge branch 'x'")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")
        self.assertEqual(
            next_version("v1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a", "feat: b\n\nBREAKING CHANGE: c"]), "0.5.0"
        )
        self.assertEqual(bump_level("0.4.1", ["feat!: a"]), "minor")

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: readme", "chore(deps): bump", "Random message"]
        self.assertIsNone(bump_level("1.0.0", commits))
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add pagination",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(core)!: rename Engine",
        "feat(config): loader\n\nBREAKING CHANGE: INI support removed",
        "docs(readme): usage",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **config:** INI support removed\n"
            "- **core:** rename Engine\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: tidy\n"
            "- docs(readme): usage\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n"
        )

    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", ["feat(ui): dark mode"])
        self.assertEqual(version, "0.9.1")
        self.assertTrue(notes.startswith("## 0.9.1\n"))
        self.assertIn("- **ui:** dark mode", notes)


if __name__ == "__main__":
    unittest.main()
