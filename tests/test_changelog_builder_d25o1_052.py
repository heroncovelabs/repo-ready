import unittest

from repo_ready.changelog_builder_d25o1_052 import (
    ParsedCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(
            parse_commit("FEAT(cli): add --json flag"),
            ParsedCommit("feat", "add --json flag", "cli"),
        )

    def test_bang_and_blank_scope(self) -> None:
        self.assertEqual(parse_commit("fix()!: drop x"), ParsedCommit("fix", "drop x", breaking=True))

    def test_breaking_footers(self) -> None:
        message = (
            "refactor(api): rework\n\nLonger body.\n\n"
            "BREAKING CHANGE: endpoint removed\n  use v2 instead\n"
            "Refs #12\nBREAKING-CHANGE: token format changed"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_changes,
            ("endpoint removed use v2 instead", "token format changed"),
        )

    def test_footer_with_crlf(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(commit.breaking_changes, ("b",))

    def test_text_that_is_not_a_breaking_footer(self) -> None:
        for body in (
            "\nBREAKING CHANGE: no blank line",
            "\n\nThis is not a BREAKING CHANGE: really",
            "\n\nbreaking change: lower case",
            "\n\nBREAKING CHANGE:",
        ):
            with self.subTest(body=body):
                self.assertFalse(parse_commit("fix: a" + body).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "Update README"):
            with self.subTest(header=header):
                commit = parse_commit(header + "\n\nBREAKING CHANGE: ignored")
                self.assertEqual(commit, ParsedCommit(None, header))
                self.assertFalse(commit.conventional)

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
        self.assertEqual(next_version("1.2.3", ["Update README"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.0", ["chore: a"]), "0.0.1")

    def test_no_commits_and_metadata(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version(" v1.2.3-rc.1+build.5 ", ["fix: a"]), "1.2.4")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-", "1.2.3-01", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_invalid_commits(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "feat: a")
        with self.assertRaises(TypeError):
            next_version("1.0.0", [1])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    COMMITS = [
        "docs: update README",
        "fix(scan): handle empty file",
        "Tidy things",
        "feat: add workspaces",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
    ]
    NOTES = (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
        "### Features\n\n- add workspaces\n\n"
        "### Fixes\n\n- **scan:** handle empty file\n\n"
        "### Other Changes\n\n- update README\n- Tidy things\n"
    )

    def test_grouped_in_order(self) -> None:
        self.assertEqual(render_release_notes("v2.0.0", self.COMMITS), self.NOTES)

    def test_empty(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("next", [])

    def test_build_release_consumes_iterator_once(self) -> None:
        release = build_release("1.4.0", iter(self.COMMITS))
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.notes, self.NOTES)
        self.assertEqual(len(release.commits), 5)


if __name__ == "__main__":
    unittest.main()
