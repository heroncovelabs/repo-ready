import unittest

from repo_ready.changelog_builder_d24e1_326 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(
                type="fix", scope=None, subject="handle empty input", breaking=False
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(api): add pagination\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add pagination")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_footer_with_continuation(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "  instead of INI.\n"
            "Refs: #42\n"
            "BREAKING-CHANGE: the --ini flag is removed\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            (
                "config files must be TOML instead of INI.",
                "the --ini flag is removed",
            ),
        )

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): ", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.type, "")
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["feat: a", "fix!: b"], "2.0.0"),
            (["chore: a\n\nBREAKING CHANGE: gone"], "2.0.0"),
            (["docs: a", "Merge branch 'x'"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1"),
            (["feat: a"], "0.5.0"),
            (["feat!: a"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
            (["chore: a"], "0.4.0"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.0", commits), expected)

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v0.0.3", [parse_commit("feat: x")]), "0.1.0")

    def test_non_conventional_breaking_text_does_not_bump(self) -> None:
        self.assertEqual(next_version("1.0.0", ["Revert BREAKING CHANGE: x"]), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json flag",
        "docs(readme): describe flags",
        "feat!: remove legacy mode",
        "fix: crash on empty file",
        "feat(api): stream results\n\nBREAKING CHANGE: results are now an iterator",
        "feat(api): add timeout option",
    ]

    def test_grouped_and_ordered_sections(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-31")
        expected = (
            "## 2.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove legacy mode\n"
            "- **api:** stream results\n"
            "  - results are now an iterator\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add timeout option\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **docs(readme):** describe flags\n"
        )
        self.assertEqual(notes, expected)

    def test_output_independent_of_commit_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_omits_empty_sections(self) -> None:
        notes = render_release_notes("0.4.1", ["fix: a"])
        self.assertEqual(notes, "## 0.4.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
