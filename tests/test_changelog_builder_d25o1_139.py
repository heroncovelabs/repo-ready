import unittest

from repo_ready.changelog_builder_d25o1_139 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(parse_commit("FEAT( cli ): add flag"), Commit("feat", "add flag", "cli"))

    def test_unscoped_and_blank_scope(self) -> None:
        self.assertEqual(parse_commit("fix: a"), Commit("fix", "a"))
        self.assertEqual(parse_commit("fix(): a"), Commit("fix", "a"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            Commit("refactor", "drop v1", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"feat: a\n\nBody.\n\n{token}: config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("config moved",))

    def test_multiline_footer_among_other_footers(self) -> None:
        commit = parse_commit(
            "fix: a\r\n\r\nRefs #1\r\nBREAKING CHANGE: first\r\n  second\r\nReviewed-by: Z"
        )
        self.assertEqual(commit.breaking_notes, ("first second",))

    def test_multiple_and_empty_footers(self) -> None:
        commit = parse_commit("fix: a\n\nBREAKING CHANGE: one\nBREAKING CHANGE: two")
        self.assertEqual(commit.breaking_notes, ("one", "two"))
        empty = parse_commit("fix: a\n\nBREAKING CHANGE:")
        self.assertTrue(empty.breaking)
        self.assertEqual(empty.breaking_notes, ())

    def test_text_outside_footers_is_not_breaking(self) -> None:
        for message in (
            "fix: a\nBREAKING CHANGE: no blank line",
            "fix: a\n\nThis mentions BREAKING CHANGE: inline",
            "fix: a\n\nProse\nBREAKING CHANGE: still body",
            "fix: a\n\nbreaking change: lower case",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'x'", "feat:no space", "feat:", "update things"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header + "\n\nbody"), Commit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework\n\nBREAKING CHANGE: gone")
        self.assertEqual(commit, Commit(None, "Rework", breaking=True, breaking_notes=("gone",)))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def assert_bumps(self, base: str, cases: dict[str, str]) -> None:
        for message, expected in cases.items():
            with self.subTest(base=base, message=message):
                self.assertEqual(next_version(base, [parse_commit(message)]), expected)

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
                "chore: a": "0.4.3",
            },
        )

    def test_highest_bump_wins(self) -> None:
        commits = [parse_commit(m) for m in ("fix: a", "feat: b", "chore!: c")]
        self.assertEqual(next_version("1.0.0", commits), "2.0.0")

    def test_no_commits_and_metadata(self) -> None:
        self.assertEqual(next_version("v1.2.3-rc.1+build.01", []), "1.2.3")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-01", "1.2.3-a..b", "1.2.3\n", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_non_commit(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    def test_grouped_output_in_order(self) -> None:
        release = build_release(
            "1.0.0",
            [
                "docs: readme",
                "fix(io): close file",
                "Merge branch 'x'",
                "feat: search",
                "feat(api)!: new auth\n\nBREAKING CHANGE: tokens expire",
                "perf: cache",
            ],
        )
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(
            release.notes,
            "## [2.0.0]\n\n"
            "### Breaking Changes\n\n- **api:** new auth\n  - tokens expire\n\n"
            "### Features\n\n- search\n\n"
            "### Fixes\n\n- **io:** close file\n- cache\n\n"
            "### Other Changes\n\n- readme\n- Merge branch 'x'\n",
        )

    def test_empty(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## [1.0.0]\n\n_No notable changes._\n")

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_release("1.0.0", "feat: a")


if __name__ == "__main__":
    unittest.main()
