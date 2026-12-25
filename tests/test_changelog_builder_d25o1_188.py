import unittest

from repo_ready.changelog_builder_d25o1_188 import (
    ParsedCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ParsedCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `env` key was removed\n"
            "and replaced by `environment`.\n"
            "Reviewed-by: Z\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `env` key was removed and replaced by `environment`.",
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nmentions BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix missing colon",
            "feat:no space",
            "feat(scope: unclosed",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch_after_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["chore: deps\n\nBREAKING CHANGE: requires Python 3.12"]
        self.assertEqual(next_version("2.5.1", commits), "3.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: typo", "Merge branch 'main'", "chore(ci): cache"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: bug"]), "0.0.2")

    def test_accepts_parsed_commits_and_v_prefix(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Tweak things",
        "feat!: drop Python 3.9",
        "fix: crash on empty file",
        "feat(api): add search\n\nBREAKING CHANGE: `find` was removed",
        "feat: add --quiet flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-01-02\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop Python 3.9\n"
            "- **api:** add search (`find` was removed)\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --quiet flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tweak things\n"
            "- update guide\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        expected = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS[::-1]), expected)
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.4.3", ["fix: bug"])
        self.assertEqual(notes, "## 0.4.3\n\n### Bug Fixes\n\n- bug\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
