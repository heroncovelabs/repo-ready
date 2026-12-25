import unittest

from repo_ready.changelog_builder_d25o5_144 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input", breaking=False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key is removed\n"
            "  use `include` instead\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `extends` key is removed use `include` instead")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "fix:missing space",
            "feat(): empty scope",
            "feat:  ",
            "",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)


class NextVersionTests(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_triggers_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["docs: typo", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rework"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: b"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: b"]), "0.0.2")

    def test_determine_bump_ignores_pre_1_0_rules(self) -> None:
        self.assertEqual(determine_bump(["feat!: x"]), MAJOR)
        self.assertEqual(determine_bump(["feat: x"]), MINOR)
        self.assertEqual(determine_bump(["fix: x"]), PATCH)
        self.assertIsNone(determine_bump(["chore: x", "WIP"]))

    def test_invalid_input(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, [])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "feat: x")


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix: crash on empty file",
        "feat(api)!: drop v1 endpoints",
        "perf: faster scan\n\nBREAKING CHANGE: cache format changed",
    ]

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- cache format changed\n"
            "- **api:** drop v1 endpoints\n"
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
            "- **deps:** bump lib\n",
        )

    def test_deterministic_regardless_of_commit_order(self) -> None:
        reversed_commits = list(reversed(self.COMMITS))
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", reversed_commits),
        )

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a", ""]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")

    def test_build_release(self) -> None:
        release = build_release("0.9.0", ["feat: x", "fix(core)!: y"])
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(release.bump, MINOR)
        self.assertTrue(release.notes.startswith("## 0.10.0\n"))
        self.assertIn("- **core:** y", release.notes)


if __name__ == "__main__":
    unittest.main()
