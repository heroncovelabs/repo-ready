import unittest

from repo_ready.changelog_builder_d26o7a_071 import (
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
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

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
            "BREAKING CHANGE: config files must now be YAML\n"
            "  instead of INI.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must now be YAML instead of INI."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main' into dev\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Merge branch 'main' into dev")

    def test_missing_space_or_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)
        self.assertFalse(parse_commit("fix: ").conventional)
        self.assertFalse(parse_commit("").conventional)


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["docs: readme", "chore: deps\n\nBREAKING CHANGE: node 20 required"]
        self.assertEqual(next_version("1.4.0", commits), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "random message"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat(api)!: rename"]), "0.4.0")
        self.assertEqual(
            next_version("0.3.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")
        self.assertEqual(next_version("0.0.1", ["fix!: a"]), "0.1.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "v1.1.0")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "abc"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    next_version(bad, ["fix: a"])

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat: a")]
        self.assertEqual(bump_level(commits), "minor")
        self.assertIsNone(bump_level(["ci: x"]))


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "refactor(core)!: remove legacy hooks",
        "fix: typo\n\nBREAKING CHANGE: output key renamed to `name`",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-26")
        expected = (
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **core:** remove legacy hooks\n"
            "- output key renamed to `name`\n"
            "\n"
            "### Features\n"
            "\n"
            "- **parser:** support arrays\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: bump deps\n"
            "- Update README\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.COMMITS)
        second = render_release_notes("1.0.0", list(self.COMMITS))
        self.assertEqual(first, second)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        version, notes = build_release("0.9.0", ["feat!: new api", "fix(io): leak"])
        self.assertEqual(version, "0.10.0")
        self.assertTrue(notes.startswith("## 0.10.0\n"))
        self.assertIn("### Breaking Changes\n\n- new api\n", notes)
        self.assertIn("### Bug Fixes\n\n- **io:** leak\n", notes)

    def test_dataclass_is_frozen(self) -> None:
        commit = parse_commit("feat: a")
        self.assertIsInstance(commit, ConventionalCommit)
        with self.assertRaises(AttributeError):
            commit.type = "fix"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
