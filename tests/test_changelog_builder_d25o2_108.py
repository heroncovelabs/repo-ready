import unittest

from repo_ready.changelog_builder_d25o2_108 import (
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(
            parse_commit("FEAT( cli ): add --json flag"),
            Commit("add --json flag", "feat", "cli"),
        )

    def test_blank_scope_and_bang(self) -> None:
        self.assertEqual(parse_commit("fix()!: x"), Commit("x", "fix", breaking=True))

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: x\n\nBody.\n\n{token}: old API removed")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("old API removed",))

    def test_multiline_and_repeated_footers(self) -> None:
        commit = parse_commit(
            "feat: x\r\n\r\nRefs: #1\r\nBREAKING CHANGE: first\r\n  continued\r\n"
            "Reviewed-by: A\r\nBREAKING CHANGE: second"
        )
        self.assertEqual(commit.breaking_notes, ("first continued", "second"))

    def test_empty_footer_is_still_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_non_footer_mentions_are_ignored(self) -> None:
        for message in (
            "fix: x\nBREAKING CHANGE: no blank line",
            "fix: x\n\nThis is not a\nBREAKING CHANGE: in prose",
            "fix: x\n\nbreaking change: lower case",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "update readme"):
            with self.subTest(header=header):
                commit = parse_commit(header)
                self.assertEqual(commit, Commit(header))
                self.assertFalse(commit.conventional)

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Drop API\n\nBREAKING CHANGE: gone")
        self.assertEqual(commit, Commit("Drop API", breaking=True, breaking_notes=("gone",)))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["feat!: a", "fix: b"], "2.0.0"),
            (["fix: a", "feat: b"], "1.3.0"),
            (["fix: a"], "1.2.4"),
            (["docs: a"], "1.2.4"),
            (["not conventional"], "1.2.4"),
            ([], "1.2.3"),
            (["", "  "], "1.2.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_zero_major_bumps(self) -> None:
        cases = [
            (["feat!: a"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
            (["feat: a"], "0.5.0"),
            (["fix: a"], "0.4.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.2", commits), expected)

    def test_prefix_and_metadata_are_dropped(self) -> None:
        self.assertEqual(next_version("v1.0.0-rc.1+build.05", ["feat: a"]), "1.1.0")

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_invalid_commits(self) -> None:
        for bad in ("feat: a", [None], [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", bad)  # type: ignore[arg-type]


class TestRenderAndBuild(unittest.TestCase):
    def test_groups_in_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix(core): crash",
            "Merge branch 'main'",
            "feat: search",
            "refactor(api)!: rename\n\nBREAKING CHANGE: use v2",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** rename\n  - use v2\n\n"
            "### Features\n\n- search\n\n"
            "### Fixes\n\n- **core:** crash\n\n"
            "### Other Changes\n\n- tidy\n- Merge branch 'main'\n"
        )
        result = build_changelog("1.4.0", (message for message in commits))
        self.assertEqual(result.version, "2.0.0")
        self.assertEqual(result.notes, expected)
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_blank_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])


if __name__ == "__main__":
    unittest.main()
