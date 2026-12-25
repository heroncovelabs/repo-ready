import unittest

from repo_ready.changelog_builder_d25o3_032 import (
    Commit,
    Release,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(parse_commit("FEAT( cli ): add flag"), Commit("feat", "add flag", "cli"))

    def test_blank_scope_is_none(self) -> None:
        self.assertEqual(parse_commit("fix(): a"), Commit("fix", "a"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            Commit("refactor", "drop v1", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: a\n\nbody\n\n{token}: config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_changes, ("config moved",))

    def test_multiline_and_multiple_footers(self) -> None:
        message = (
            "feat: a\r\n\r\nRefs: #1\r\nBREAKING CHANGE: first\r\n  continued\r\n"
            "Reviewed-by: Z\r\nBREAKING CHANGE: second"
        )
        self.assertEqual(parse_commit(message).breaking_changes, ("first continued", "second"))

    def test_text_that_is_not_a_footer(self) -> None:
        for message in (
            "fix: a\nBREAKING CHANGE: no blank line",
            "fix: a\n\nbody mentions\nBREAKING CHANGE: mid paragraph",
            "fix: a\n\nbreaking change: lower case",
            "fix: a\n\nBREAKING CHANGE:   ",
        ):
            with self.subTest(message=message):
                self.assertEqual(parse_commit(message), Commit("fix", "a"))

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "update readme"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework\n\nBREAKING CHANGE: gone")
        self.assertEqual(commit, Commit(None, "Rework", breaking=True, breaking_changes=("gone",)))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["docs: a", "whatever"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.0", ["chore: a"]), "0.0.1")

    def test_no_commits_and_metadata(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version(" v1.0.0-rc.1+build.5 ", ["feat: a"]), "1.1.0")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3+a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_bare_string_messages(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "feat: a")


class TestRender(unittest.TestCase):
    def test_grouped_order(self) -> None:
        messages = [
            "chore: tidy",
            "fix(io): close file",
            "feat: add x",
            "Merge branch 'main'",
            "feat(api)!: new shape\n\nBREAKING CHANGE: field renamed",
            "feat: add y",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** new shape\n  - field renamed\n\n"
            "### Features\n\n- add x\n- add y\n\n"
            "### Fixes\n\n- **io:** close file\n\n"
            "### Other Changes\n\n- tidy\n- Merge branch 'main'\n"
        )
        self.assertEqual(render_release_notes("2.0.0", messages), expected)
        self.assertEqual(build_release("1.0.0", iter(messages)), Release("2.0.0", expected))

    def test_empty(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_invalid_version(self) -> None:
        for bad in ("", "  ", "1\n2", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes(bad, [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
