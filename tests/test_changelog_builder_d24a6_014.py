import unittest

from repo_ready.changelog_builder_d24a6_014 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("feat: add login"),
            ConventionalCommit(type="feat", scope=None, subject="add login"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change in the body.\n"
            "\n"
            "BREAKING CHANGE: the `name` key is now required\n"
            "and must be unique.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `name` key is now required and must be unique.",
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output changed")

    def test_breaking_footer_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(x): ", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message.strip())

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: bug"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: x\n\nBREAKING CHANGE: removed flag"]
        self.assertEqual(next_version("v1.2.3", commits), "2.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        commits = ["chore: x\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: readme", "Merge branch 'main'", "chore(ci): bump"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: x")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: x"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add pagination",
        "feat: export csv",
        "fix: crash on empty file",
        "refactor(core)!: rename Engine",
        "feat: config v2\n\nBREAKING CHANGE: old config files are rejected",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2024-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **core:** rename Engine\n"
            "- old config files are rejected\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add pagination\n"
            "- export csv\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: bump deps\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2024-01-31"), expected
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: typo"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- typo\n",
        )
        self.assertEqual(render_release_notes("0.1.1", []), "## 0.1.1\n")


if __name__ == "__main__":
    unittest.main()
