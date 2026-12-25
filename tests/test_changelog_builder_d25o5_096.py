import unittest

from repo_ready.changelog_builder_d25o5_096 import (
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
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Explain the change.\n\n"
            "BREAKING CHANGE: the `colour` key is now `color`\n"
            "and must be lower case.\n"
            "Refs: #42\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `colour` key is now `color`\nand must be lower case.",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\r\n\r\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_breaking_text_in_header_area_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\nBREAKING CHANGE: not a footer")
        self.assertFalse(commit.breaking)

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nbody")
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.subject, message)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat(x)!: b"]), "major")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertIsNone(bump_level(["chore: a", "Merge branch"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0"
        )

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): fix typo",
        "fix(cli): exit code on error",
        "Merge branch 'main'",
        "feat: add --json flag",
        "feat(api)!: rename endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files\n  now raise.",
        "feat(cli): colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 - 2026-12-25\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- crash on empty file\n"
            "  - empty files now raise.\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **cli:** colour output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge branch 'main'\n"
            "- **docs(readme):** fix typo\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-12-25"), expected
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
