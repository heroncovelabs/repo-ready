import unittest

from repo_ready.changelog_builder_d25o5_056 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(parse_commit("FEAT( cli ): add flag"), Commit("feat", "add flag", "cli"))

    def test_blank_scope_and_bang(self) -> None:
        self.assertEqual(parse_commit("fix()!: x"), Commit("fix", "x", breaking=True))

    def test_breaking_footer_with_body_and_continuation(self) -> None:
        message = (
            "feat(api): new auth\r\n\r\nBody text.\r\n\r\n"
            "Refs #12\r\nBREAKING CHANGE: tokens expire\r\n  after one hour\r\n"
            "Reviewed-by: Sam"
        )
        self.assertEqual(
            parse_commit(message),
            Commit("feat", "new auth", "api", True, ("tokens expire after one hour",)),
        )

    def test_hyphenated_and_multiple_footers(self) -> None:
        commit = parse_commit("fix: a\n\nBREAKING-CHANGE: one\nBREAKING CHANGE: two")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("one", "two"))

    def test_text_that_is_not_a_footer_is_not_breaking(self) -> None:
        for message in (
            "fix: a\nBREAKING CHANGE: no blank line",
            "fix: a\n\nThis mentions BREAKING CHANGE: inline",
            "fix: a\n\nbreaking change: lower case",
            "fix: BREAKING CHANGE: in subject",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "update readme"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework\n\nBREAKING CHANGE: gone")
        self.assertEqual(commit, Commit(None, "Rework", None, True, ("gone",)))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["update readme"]), "1.2.4")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.0", [Commit("chore", "a")]), "0.0.1")

    def test_no_commits_and_metadata(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version(" v1.0.0-rc.1+b.5 ", ["feat: a"]), "1.1.0")

    def test_errors(self) -> None:
        for bad in ("", "1.2", "01.0.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", "feat: a")
        with self.assertRaises(TypeError):
            next_version("1.0.0", [1])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_in_order(self) -> None:
        commits = [
            "docs: readme",
            "fix(io): close file",
            "Merge branch 'x'",
            "feat: search",
            "perf: cache",
            "refactor(api)!: drop v1\n\nBREAKING CHANGE: use v2",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** drop v1\n  - use v2\n\n"
            "### Features\n\n- search\n\n"
            "### Fixes\n\n- **io:** close file\n- cache\n\n"
            "### Other Changes\n\n- readme\n- Merge branch 'x'\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)
        self.assertEqual(render_release_notes("2.0.0", iter(commits)), expected)

    def test_empty(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "feat: a")


if __name__ == "__main__":
    unittest.main()
