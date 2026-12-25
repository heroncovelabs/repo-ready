import unittest

from repo_ready.changelog_builder_d25o2_056 import (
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
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit, ConventionalCommit("feat", "cli", "add --json flag", False))

    def test_type_is_lowercased(self) -> None:
        commit = parse_commit("Feat(Api): add endpoint")
        assert commit is not None
        self.assertEqual((commit.type, commit.scope), ("feat", "Api"))

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.10")
        self.assertEqual(
            commit, ConventionalCommit("refactor", "core", "drop python 3.10", True)
        )

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(api): new auth flow\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: tokens must now be passed\n"
            "  in the Authorization header\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("tokens must now be passed in the Authorization header",),
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: config key renamed")
        assert commit is not None
        self.assertEqual(commit.breaking_notes, ("config key renamed",))

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a real footer")
        assert commit is not None
        self.assertFalse(commit.breaking)

    def test_non_conventional_messages(self) -> None:
        for message in (
            "",
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "1fix: leading digit",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: removed"]), "2.0.0"
        )

    def test_perf_is_patch(self) -> None:
        self.assertEqual(next_version("1.0.0", ["perf(db): faster query"]), "1.0.1")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rework"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: renamed"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: new", "fix: bug"]), "0.0.2")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.0", ["feat: x"]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])

    def test_bump_level(self) -> None:
        self.assertEqual(bump_level(["feat!: x"]), "major")
        self.assertEqual(bump_level(["feat!: x"], pre_1_0=True), "minor")
        self.assertEqual(bump_level(["feat: x"], pre_1_0=True), "patch")
        self.assertIsNone(bump_level(["chore: x", "random"]))


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump pytest",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json flag",
        "feat(api)!: remove v1 endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat: colour output",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-01-02\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- empty files now raise\n"
        "- **api:** remove v1 endpoints\n"
        "\n"
        "### Features\n"
        "\n"
        "- colour output\n"
        "- **api:** remove v1 endpoints\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- chore(deps): bump pytest\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02"),
            self.EXPECTED,
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        reversed_notes = render_release_notes(
            "2.0.0", list(reversed(self.MESSAGES)), date="2026-01-02"
        )
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix(io): close handle"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- **io:** close handle\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", ["", "   "]),
            "## 1.0.0\n\nNo notable changes.\n",
        )


if __name__ == "__main__":
    unittest.main()
