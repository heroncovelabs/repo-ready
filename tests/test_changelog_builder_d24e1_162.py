import unittest

from repo_ready.changelog_builder_d24e1_162 import (
    ConventionalCommit,
    build_release,
    compute_next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        self.assertEqual(
            parse_commit("FEAT( cli ): add --json"),
            ConventionalCommit("add --json", "feat", "cli"),
        )

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(
            parse_commit("refactor(api)!: drop v1"),
            ConventionalCommit("drop v1", "refactor", "api", breaking=True),
        )

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"fix: a\n\nBody.\n\n{token}: config moved\nto TOML\nRefs: #1")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_description, "config moved to TOML")

    def test_footer_after_other_footer_with_crlf(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nRefs #12\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(commit, ConventionalCommit("a", "fix", None, True, "gone"))

    def test_text_that_is_not_a_footer(self) -> None:
        for message in (
            "fix: a\nBREAKING CHANGE: no blank line",
            "fix: a\n\nThis mentions BREAKING CHANGE: inline",
            "fix: a\n\nbreaking change: lower case",
            "fix: a\n\nSome body\nBREAKING CHANGE: mid paragraph",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional_commits(self) -> None:
        for header in ("Merge branch 'main'", "feat add thing", "feat:no space", "feat:"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(header), ConventionalCommit(header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rewrite\n\nBREAKING CHANGE: all new")
        self.assertEqual(commit, ConventionalCommit("Rewrite", breaking=True, breaking_description="all new"))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestComputeNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(compute_next_version("1.4.2", ["feat!: a", "fix: b"]), "2.0.0")
        self.assertEqual(compute_next_version("1.4.2", ["fix: a", "feat: b"]), "1.5.0")
        self.assertEqual(compute_next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(compute_next_version("1.4.2", ["update stuff"]), "1.4.3")

    def test_zero_major_bumps(self) -> None:
        self.assertEqual(compute_next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(compute_next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(compute_next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(compute_next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(compute_next_version("0.0.0", ["chore: a"]), "0.0.1")

    def test_no_commits_and_prefix(self) -> None:
        self.assertEqual(compute_next_version("1.2.3", []), "1.2.3")
        self.assertEqual(compute_next_version(" v1.2.3-rc.1+b.2 ", ["fix: a"]), "1.2.4")

    def test_errors(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3-", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute_next_version(bad, [])  # type: ignore[arg-type]
        for commits in ("feat: a", [42]):
            with self.subTest(commits=commits), self.assertRaises(TypeError):
                compute_next_version("1.0.0", commits)  # type: ignore[arg-type]


class TestRenderAndBuild(unittest.TestCase):
    MESSAGES = [
        "chore: tidy",
        "fix(scan): handle empty file",
        "feat: workspaces",
        "Merge branch 'x'",
        "feat(api)!: new auth\n\nBREAKING CHANGE: tokens required",
    ]
    NOTES = (
        "## 2.0.0\n\n"
        "### Breaking Changes\n\n- **api:** new auth\n  - tokens required\n\n"
        "### Features\n\n- workspaces\n\n"
        "### Fixes\n\n- **scan:** handle empty file\n\n"
        "### Other Changes\n\n- tidy\n- Merge branch 'x'\n"
    )

    def test_grouped_order(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), self.NOTES)

    def test_build_release_accepts_generator(self) -> None:
        release = build_release("1.3.0", (message for message in self.MESSAGES))
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.notes, self.NOTES)

    def test_empty(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")

    def test_blank_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])


if __name__ == "__main__":
    unittest.main()
