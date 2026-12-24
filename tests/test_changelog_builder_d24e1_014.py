import unittest

from repo_ready.changelog_builder_d24e1_014 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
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
            "feat: new config loader\n\n"
            "Body paragraph.\n\n"
            "BREAKING CHANGE: config files must now be YAML\n"
            "and live in the project root.\n"
            "Refs: #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must now be YAML and live in the project root.",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into feature",
            "feat:missing space",
            "feat(): \n",
            "(scope): no type",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip().splitlines()[0])

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["refactor!: a"]), "0.1.0")

    def test_no_bump_for_other_commits(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: a", "chore(ci): b", "Random commit"]),
            "1.2.3",
        )
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "Tweak whitespace",
        "feat(parser): support arrays",
        "feat!: drop python 3.8\n\nBREAKING CHANGE: python 3.9+ is required",
        "fix: crash on empty file",
        "chore(deps)!: bump core",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(
            notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- **deps:** bump core\n"
            "- python 3.9+ is required\n\n"
            "### Features\n\n"
            "- **parser:** support arrays\n"
            "- drop python 3.8\n\n"
            "### Bug Fixes\n\n"
            "- **cli:** exit code on error\n"
            "- crash on empty file\n\n"
            "### Other Changes\n\n"
            "- Tweak whitespace\n"
            "- chore(deps): bump core\n"
            "- docs: update guide\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        expected = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(
            render_release_notes("2.0.0", list(reversed(self.COMMITS))), expected
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


class BuildReleaseTests(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", ["feat: a", "Merge pull request #1"])
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(
            release.notes,
            "## 0.10.0\n\n### Features\n\n- a\n\n### Other Changes\n\n"
            "- Merge pull request #1\n",
        )


if __name__ == "__main__":
    unittest.main()
