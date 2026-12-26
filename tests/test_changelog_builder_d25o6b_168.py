import unittest

from repo_ready.changelog_builder_d25o6b_168 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    build_release,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and YAML is no longer read\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must be TOML and YAML is no longer read",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: env var renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "env var renamed")

    def test_footer_token_in_header_position_is_not_breaking_footer(self) -> None:
        self.assertFalse(parse_commit("docs: mention BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "fix: ",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class NextVersionTests(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "feat!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: removed flag"]),
            "2.0.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertIsNone(bump_kind("1.2.3", ["chore: a"]))
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: drop v1"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: renamed"]), "0.5.0"
        )
        self.assertEqual(bump_kind("0.4.2", ["feat!: x"]), MINOR)

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")
        self.assertEqual(bump_kind("0.4.2", ["fix: a"]), PATCH)

    def test_bump_kind_major(self) -> None:
        self.assertEqual(bump_kind("2.0.0", ["fix: a", "chore!: b"]), MAJOR)

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(api)!: drop v1 routes",
        "feat(config): new loader\n\nBREAKING CHANGE: config files must be TOML",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- **api:** drop v1 routes\n"
            "- **config:** config files must be TOML\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** bump lib\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-01-02"), expected
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n"
        )


class BuildReleaseTests(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.3.1", iter(["feat!: new api", "fix: typo"]))
        self.assertEqual(release.version, "0.4.0")
        self.assertEqual(release.bump, MINOR)
        self.assertTrue(release.notes.startswith("## 0.4.0\n"))
        self.assertIn("### ⚠ BREAKING CHANGES\n\n- new api\n", release.notes)
        self.assertIn("### Bug Fixes\n\n- typo\n", release.notes)


if __name__ == "__main__":
    unittest.main()
