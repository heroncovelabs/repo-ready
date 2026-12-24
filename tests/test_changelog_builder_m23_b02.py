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
        self.assertEqual(parse_commit("FEAT( cli ): add flag"), Commit("add flag", "feat", "cli"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            Commit("drop v1", "refactor", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: a\r\n\r\nBody.\r\n\r\n{token}: config\r\n  renamed")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("config renamed",))

    def test_footer_among_other_footers(self) -> None:
        commit = parse_commit("fix: a\n\nRefs #12\nBREAKING CHANGE: gone\nReviewed-by: Z")
        self.assertEqual(commit.breaking_notes, ("gone",))

    def test_empty_footer_value_is_still_breaking(self) -> None:
        commit = parse_commit("fix: a\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_body_mentions_are_not_footers(self) -> None:
        for message in (
            "fix: a\n\nThis is not a BREAKING CHANGE: really",
            "fix: a\n\nsome body\nBREAKING CHANGE: no blank line before",
            "fix: a\n\nbreaking change: lower case",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(header))

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["Update stuff"]), "1.2.4")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.0", ["chore: a"]), "0.0.1")

    def test_no_commits_and_blank_messages(self) -> None:
        self.assertEqual(next_version("v1.2.3-rc.1+b.5", []), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["", "  \n"]), "1.2.3")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-01", "1.2.3\n", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_invalid_commits(self) -> None:
        for bad in ("feat: a", [None], [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", bad)  # type: ignore[arg-type]


class TestRelease(unittest.TestCase):
    def test_grouped_notes_in_order(self) -> None:
        messages = [
            "docs: readme",
            "fix(scan): crash",
            "Merge branch 'x'",
            "feat: workspaces",
            "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
            "fix: typo",
        ]
        release = build_release("1.0.0", iter(messages))
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(
            release.notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
            "### Features\n\n- workspaces\n\n"
            "### Fixes\n\n- **scan:** crash\n- typo\n\n"
            "### Other Changes\n\n- readme\n- Merge branch 'x'\n",
        )
        self.assertEqual(release, build_release("1.0.0", messages))

    def test_empty_notes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_invalid_render_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("next", [])


if __name__ == "__main__":
    unittest.main()
