import unittest

from repo_ready.changelog_builder_m23_b02 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(
            parse_commit("FEAT(cli): add --json flag\n"),
            Commit("add --json flag", "feat", "cli"),
        )

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            Commit("drop v1", "refactor", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(
                    f"fix: a\r\n\r\nBody.\r\n\r\n{token}: config key\r\n"
                    "was renamed\r\nRefs #12"
                )
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_description, "config key was renamed")

    def test_footer_after_another_footer(self) -> None:
        commit = parse_commit("fix: a\n\nRefs: #1\nBREAKING CHANGE: gone")
        self.assertEqual(commit.breaking_description, "gone")

    def test_prose_mentions_are_not_footers(self) -> None:
        for body in (
            "\n\nThis is not a BREAKING CHANGE: really",
            "\n\nbreaking change: lower case",
            "\nBREAKING CHANGE: no blank line",
            "\n\nBody text\nBREAKING CHANGE: inside a paragraph",
        ):
            with self.subTest(body=body):
                self.assertFalse(parse_commit("fix: a" + body).breaking)

    def test_non_conventional_commits(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "update stuff"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header + "\n\nbody"), Commit(header))

    def test_non_conventional_commit_keeps_breaking_footer(self) -> None:
        commit = parse_commit("Remove old API\n\nBREAKING CHANGE: removed")
        self.assertIsNone(commit.type)
        self.assertTrue(commit.breaking)

    def test_blank_and_non_string(self) -> None:
        self.assertIsNone(parse_commit(" \n\n "))
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def assert_bumps(self, base: str, expected: dict[str, str]) -> None:
        for message, version in expected.items():
            with self.subTest(base=base, message=message):
                self.assertEqual(next_version(base, [parse_commit(message)]), version)

    def test_stable_bumps(self) -> None:
        self.assert_bumps(
            "1.4.2",
            {"feat!: a": "2.0.0", "feat: a": "1.5.0", "fix: a": "1.4.3", "wip": "1.4.3"},
        )

    def test_zero_major_bumps(self) -> None:
        self.assert_bumps(
            "0.4.2",
            {
                "feat!: a": "0.5.0",
                "fix: a\n\nBREAKING CHANGE: b": "0.5.0",
                "feat: a": "0.5.0",
                "fix: a": "0.4.3",
            },
        )

    def test_highest_bump_wins(self) -> None:
        commits = [Commit("a", "fix"), Commit("b", "feat"), Commit("c", "docs")]
        self.assertEqual(next_version("v1.0.0+build.1", commits), "1.1.0")

    def test_no_commits(self) -> None:
        self.assertEqual(next_version("v1.2.3+abc", []), "1.2.3")
        self.assertEqual(next_version("1.2.3-rc.1", []), "1.2.3-rc.1")

    def test_prerelease_base(self) -> None:
        self.assert_bumps(
            "1.3.0-rc.1", {"feat: a": "1.3.0", "fix: a": "1.3.0", "feat!: a": "2.0.0"}
        )
        self.assert_bumps("2.0.0-rc.1", {"feat!: a": "2.0.0"})
        self.assert_bumps("1.3.1-rc.1", {"feat: a": "1.4.0"})

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-01", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]


class TestBuildRelease(unittest.TestCase):
    def test_grouped_notes_in_order(self) -> None:
        messages = [
            "update readme",
            "fix(scan): handle empty file",
            "",
            "feat: add workspaces",
            "chore!: drop Python 3.10",
            "feat(cli): add flag\n\nBREAKING CHANGE: output changed",
        ]
        release = build_release("1.0.0", messages)
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(len(release.commits), 5)
        self.assertEqual(
            release.notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- drop Python 3.10\n"
            "- **cli:** add flag — output changed\n\n"
            "### Features\n\n"
            "- add workspaces\n\n"
            "### Fixes\n\n"
            "- **scan:** handle empty file\n\n"
            "### Other Changes\n\n"
            "- update readme\n",
        )
        self.assertEqual(release, build_release("1.0.0", iter(messages)))

    def test_no_changes(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_release("1.0.0", "feat: a")


if __name__ == "__main__":
    unittest.main()
