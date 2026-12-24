import unittest

from repo_ready.changelog_builder_d24a6_089 import (
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("feat: add login page"),
            Commit(type="feat", scope=None, subject="add login page"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input\n\nLonger body.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(API): thing").type, "feat")

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "of strings instead of a single string.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "the `paths` key is now a list of strings instead of a single string.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: tweak\n\nbreaking change: nope").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into dev",
            "update readme",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)

    def test_non_conventional_footer_is_ignored(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Update stuff")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), "major")
        self.assertIsNone(bump_level(["chore: a", "random message"]))
        self.assertIsNone(bump_level([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat(ui): a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: a\n\nBREAKING CHANGE: moved docs"]), "2.0.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: a", "WIP"]), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v2.0.0", ["fix: a"]), "2.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump pytest",
        "fix(parser): handle empty input",
        "feat(cli): add --json flag",
        "Merge branch 'main'",
        "feat: support config files",
        "feat(api)!: remove v1 endpoints",
        "fix: correct typo\n\nBREAKING CHANGE: renamed the `colour` option",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- correct typo - renamed the `colour` option\n"
            "- **api:** remove v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- support config files\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle empty input\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge branch 'main'\n"
            "- chore: **deps:** bump pytest\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES, date="2026-01-02"), expected
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.MESSAGES)
        backward = render_release_notes("1.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


if __name__ == "__main__":
    unittest.main()
