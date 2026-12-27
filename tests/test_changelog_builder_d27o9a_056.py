import unittest

from repo_ready.changelog_builder_d27o9a_056 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("feat: add login"),
            ConventionalCommit("feat", None, "add login", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key\n"
            "is now required\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `paths` key is now required"
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output format changed")

    def test_breaking_footer_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_messages(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "",
            "   \n  ",
            "Merge branch 'main'\n\nfeat: hidden in body",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(determine_bump(["fix: a", "docs: b"]), PATCH)
        self.assertEqual(determine_bump(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(determine_bump(["feat: a", "chore!: b"]), MAJOR)
        self.assertIsNone(determine_bump(["docs: a", "Update README"]))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rework"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(
            next_version("v1.2.3", ["docs: a", "Update README"]), "1.2.3"
        )
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(parser): handle empty input",
        "docs(readme): fix typo",
        "feat: add login",
        "feat(cli)!: rename --out flag",
        "fix: crash on exit\n\nBREAKING CHANGE: exit code is now 2",
        "feat(api): add pagination",
        "chore: bump deps",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- exit code is now 2\n"
            "- **cli:** rename --out flag\n"
            "\n"
            "### Features\n"
            "\n"
            "- add login\n"
            "- **api:** add pagination\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **parser:** handle empty input\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **chore:** bump deps\n"
            "- **docs(readme):** fix typo\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Fixes\n\n- a\n",
        )

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", ["", "  "]),
            "## 1.0.0\n\nNo notable changes.\n",
        )


if __name__ == "__main__":
    unittest.main()
