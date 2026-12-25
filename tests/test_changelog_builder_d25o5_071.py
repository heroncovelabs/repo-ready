import unittest

from repo_ready.changelog_builder_d25o5_071 import (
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
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat(api): add endpoint").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.10")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must now be TOML\n"
            "and live in the project root.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must now be TOML and live in the project root.",
        )
        self.assertIn("Rewrites the loader.", commit.body)

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_footer_token_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "WIP", "feat add thing", "fix:missing space"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message(self) -> None:
        commit = parse_commit("")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.subject, "")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "fix!: c"]), "major")
        self.assertIsNone(bump_level(["docs: a", "chore(ci): b", "Update"]))
        self.assertIsNone(bump_level([]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat(api)!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        commit = ConventionalCommit(type="feat", scope=None, subject="x")
        self.assertEqual(next_version("v2.0.0", [commit]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "feat(api)!: remove v1 endpoints",
        "fix: crash\n\nBREAKING CHANGE: config key renamed",
        "docs(readme): usage",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- config key renamed\n"
            "- **api:** remove v1 endpoints\n"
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
            "- chore: bump deps\n"
            "- docs: **readme:** usage\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.3.1", ["feat(ui): dark mode", "fix: typo"])
        self.assertEqual(release.version, "0.4.0")
        self.assertTrue(release.notes.startswith("## 0.4.0\n"))
        self.assertIn("- **ui:** dark mode", release.notes)
        self.assertIn("- typo", release.notes)


if __name__ == "__main__":
    unittest.main()
