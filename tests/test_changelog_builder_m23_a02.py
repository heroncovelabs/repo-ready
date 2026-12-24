import unittest

from repo_ready.changelog_builder_m23_a02 import (
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(parse_commit("FEAT( cli ): add flag"), Commit("feat", "add flag", "cli"))

    def test_blank_scope_is_none(self) -> None:
        self.assertEqual(parse_commit("fix(): x"), Commit("fix", "x"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            Commit("refactor", "drop v1", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE: ", "BREAKING-CHANGE: ", "BREAKING CHANGE #"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: x\n\nBody.\n\n{token}config moved")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("config moved",))

    def test_multiline_footer_ends_at_next_footer(self) -> None:
        commit = parse_commit(
            "feat: x\r\n\r\nBREAKING CHANGE: first\r\n  second\r\n\r\nthird\r\n"
            "Signed-off-by: A\r\nBREAKING CHANGE: other"
        )
        self.assertEqual(commit.breaking_notes, ("first second third", "other"))

    def test_empty_footer_is_still_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_text_that_is_not_a_footer(self) -> None:
        for message in (
            "fix: x\nBREAKING CHANGE: no blank line",
            "fix: x\n\nbreaking change: lower case",
            "fix: x\n\nThis is not a BREAKING CHANGE: mid line",
            "fix: x\n\nBREAKING CHANGE:no space",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", ""):
            with self.subTest(header=header):
                commit = parse_commit(header)
                self.assertEqual(commit, Commit(None, header))
                self.assertFalse(commit.conventional)

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rewrite\n\nBREAKING CHANGE: all of it")
        self.assertEqual(commit, Commit(None, "Rewrite", None, True, ("all of it",)))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = (
            (["fix: a", "feat!: b"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
            (["fix: a", "feat: b"], "1.5.0"),
            (["fix: a"], "1.4.3"),
            (["docs: a"], "1.4.3"),
            (["Update things"], "1.4.3"),
            ([], "1.4.2"),
        )
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.4.2", commits), expected)

    def test_zero_major_bumps(self) -> None:
        cases = (
            (["feat!: a"], "0.4.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "0.4.0"),
            (["feat: a"], "0.4.0"),
            (["fix: a"], "0.3.8"),
            (["wip"], "0.3.8"),
            ([], "0.3.7"),
        )
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.3.7", commits), expected)

    def test_prefix_and_metadata_are_dropped(self) -> None:
        self.assertEqual(next_version(" v1.0.0-rc.1+build.5 ", ["feat: a"]), "1.1.0")

    def test_invalid_versions_raise(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3.4", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_invalid_commits_raise(self) -> None:
        for bad in ("feat: a", [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", bad)  # type: ignore[arg-type]


class TestRenderAndBuild(unittest.TestCase):
    def test_groups_in_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: bug",
            "feat(cli): flag",
            "Merge branch 'x'",
            "perf: faster",
            "feat(api)!: drop v1\n\nBREAKING CHANGE: use v2",
        ]
        self.assertEqual(
            render_release_notes("2.0.0", commits),
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** drop v1\n  - use v2\n\n"
            "### Features\n\n- **cli:** flag\n\n"
            "### Fixes\n\n- bug\n- faster\n\n"
            "### Other Changes\n\n- tidy\n- Merge branch 'x'\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_blank_message(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", [""]),
            "## 1.0.0\n\n### Other Changes\n\n- (no subject)\n",
        )

    def test_blank_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", [])

    def test_build_accepts_generator(self) -> None:
        release = build_changelog("0.1.0", (m for m in ["feat: a"]))
        self.assertEqual(release.version, "0.2.0")
        self.assertEqual(release.notes, "## 0.2.0\n\n### Features\n\n- a\n")


if __name__ == "__main__":
    unittest.main()
