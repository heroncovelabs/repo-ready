import unittest

from repo_ready.changelog_builder_d25o1_088 import (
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
            parse_commit("refactor(api)!: drop endpoint"),
            Commit("drop endpoint", "refactor", "api", breaking=True),
        )

    def test_blank_scope_is_none(self) -> None:
        self.assertEqual(parse_commit("fix(): x"), Commit("x", "fix"))

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: x\n\nBody.\n\n{token}: config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_description, "config moved")

    def test_multiline_footer_among_other_footers(self) -> None:
        message = (
            "feat: x\r\n\r\nRefs #12\r\nBREAKING CHANGE: first\r\n"
            "  second\r\nReviewed-by: someone"
        )
        self.assertEqual(parse_commit(message).breaking_description, "first second")

    def test_body_mentions_are_not_footers(self) -> None:
        for message in (
            "fix: x\n\nThis is not a BREAKING CHANGE: really",
            "fix: x\n\nSome body\nBREAKING CHANGE: no blank line before",
            "fix: x\n\nbreaking change: lower case",
            "fix: x\n\nBREAKING CHANGE:",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat: ", "update stuff"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(header.strip()))

    def test_non_conventional_breaking_footer(self) -> None:
        commit = parse_commit("Rework\n\nBREAKING CHANGE: gone")
        self.assertEqual(
            commit, Commit("Rework", breaking=True, breaking_description="gone")
        )

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["update stuff"]), "1.2.4")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.0", ["chore: a"]), "0.0.1")

    def test_no_commits_and_metadata(self) -> None:
        self.assertEqual(next_version("v1.2.3-rc.1+build", []), "1.2.3")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.0.0", "1.0.0.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_invalid_commits(self) -> None:
        for bad in ("feat: a", [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", bad)  # type: ignore[arg-type]


class TestRenderAndBuild(unittest.TestCase):
    MESSAGES = [
        "docs: readme",
        "fix(core): crash",
        "feat: search",
        "Merge branch 'x'",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
    ]
    BODY = (
        "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
        "### Features\n\n- search\n\n"
        "### Fixes\n\n- **core:** crash\n\n"
        "### Other Changes\n\n- readme\n- Merge branch 'x'\n"
    )

    def test_grouped_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES), "## 2.0.0\n\n" + self.BODY
        )

    def test_empty(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_blank_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])

    def test_build_release_accepts_generator(self) -> None:
        version, notes = build_release("1.0.0", (m for m in self.MESSAGES))
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, "## 2.0.0\n\n" + self.BODY)


if __name__ == "__main__":
    unittest.main()
