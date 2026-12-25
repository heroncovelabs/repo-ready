import unittest

from repo_ready.changelog_builder_d25o1_039 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(parse_commit("FEAT(cli): add flag"), Commit("feat", "add flag", "cli"))

    def test_blank_scope_is_none(self) -> None:
        self.assertEqual(parse_commit("fix( ): a"), Commit("fix", "a"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            Commit("refactor", "drop v1", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: a\n\nBody.\n\n{token}: config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("config moved",))

    def test_multiline_footer_among_other_footers(self) -> None:
        commit = parse_commit(
            "feat: a\r\n\r\nRefs #12\r\nBREAKING CHANGE: first\r\n  second\r\n"
            "Reviewed-by: Sam"
        )
        self.assertEqual(commit.breaking_notes, ("first second",))

    def test_footer_without_text_is_still_breaking(self) -> None:
        commit = parse_commit("fix: a\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_body_text_is_not_a_footer(self) -> None:
        for message in (
            "fix: a\n\nThis is not a\nBREAKING CHANGE: really",
            "fix: a\n\nbreaking change: lower case",
            "fix: a\nBREAKING CHANGE: no blank line",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "update readme"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), Commit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework storage\n\nBREAKING CHANGE: new format")
        self.assertEqual(
            commit,
            Commit(None, "Rework storage", breaking=True, breaking_notes=("new format",)),
        )

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def _next(self, base: str, *messages: str) -> str:
        return next_version(base, [parse_commit(message) for message in messages])

    def test_stable_bumps(self) -> None:
        self.assertEqual(self._next("1.2.3", "fix: a", "feat: b", "feat!: c"), "2.0.0")
        self.assertEqual(self._next("1.2.3", "fix: a", "feat: b"), "1.3.0")
        self.assertEqual(self._next("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(self._next("1.2.3", "whatever"), "1.2.4")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(self._next("0.4.2", "feat!: a"), "0.5.0")
        self.assertEqual(self._next("0.4.2", "fix: a\n\nBREAKING CHANGE: b"), "0.5.0")
        self.assertEqual(self._next("0.4.2", "feat: a"), "0.5.0")
        self.assertEqual(self._next("0.4.2", "fix: a"), "0.4.3")
        self.assertEqual(self._next("0.0.1", "feat!: a"), "0.1.0")

    def test_no_commits_and_metadata(self) -> None:
        self.assertEqual(next_version("v1.2.3-rc.1+build.5", []), "1.2.3")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-01", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_non_commit(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    def test_grouped_order(self) -> None:
        release = build_release(
            "1.0.0",
            [
                "docs: readme",
                "fix(core): crash",
                "feat: search",
                "Merge branch 'x'",
                "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
            ],
        )
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(len(release.commits), 5)
        self.assertEqual(
            release.notes,
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
            "### Features\n\n- search\n\n"
            "### Fixes\n\n- **core:** crash\n\n"
            "### Other Changes\n\n- readme\n- Merge branch 'x'\n",
        )

    def test_empty(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_release("1.0.0", "feat: a")


if __name__ == "__main__":
    unittest.main()
