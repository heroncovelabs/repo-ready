import unittest

from repo_ready.changelog_builder_m23_c02 import (
    Commit,
    build_release,
    compute_next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit_with_bang(self) -> None:
        self.assertEqual(
            parse_commit("FEAT( api )!: drop v1"),
            Commit("feat", "drop v1", "api", breaking=True),
        )

    def test_plain_and_blank_scope(self) -> None:
        self.assertEqual(parse_commit("\n\nfix(): a bug\n"), Commit("fix", "a bug"))

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(
                    f"fix: a\n\nSome body.\n\n{token}: config moved\nto a new file\nRefs #12"
                )
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_description, "config moved to a new file")

    def test_footer_after_other_footer(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nRefs: #1\r\nBREAKING CHANGE: gone")
        self.assertEqual(commit.breaking_description, "gone")

    def test_empty_footer_value_is_still_breaking(self) -> None:
        commit = parse_commit("fix: a\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_text_outside_footer_section_is_not_breaking(self) -> None:
        for message in (
            "fix: a\nBREAKING CHANGE: no blank line",
            "fix: a\n\nWe discuss\nBREAKING CHANGE: inside a paragraph",
            "fix: a\n\nbreaking change: lower case",
        ):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).breaking)

    def test_non_conventional(self) -> None:
        for header in ("Merge branch 'main'", "feat:no space", "feat:", "update stuff"):
            with self.subTest(header=header):
                commit = parse_commit(header)
                self.assertEqual(commit, Commit(None, header))
                self.assertFalse(commit.conventional)

    def test_non_conventional_with_breaking_footer(self) -> None:
        commit = parse_commit("Rework\n\nBREAKING CHANGE: all new")
        self.assertEqual(commit, Commit(None, "Rework", None, True, "all new"))

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestComputeNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["feat!: a", "feat: b"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
            (["fix: a", "feat: b"], "1.5.0"),
            (["fix: a"], "1.4.3"),
            (["docs: a"], "1.4.3"),
            (["not conventional"], "1.4.3"),
            ([], "1.4.2"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(compute_next_version("1.4.2", commits), expected)

    def test_pre_one_zero_bumps(self) -> None:
        cases = [("feat!: a", "0.4.0"), ("feat: a", "0.4.0"), ("fix: a", "0.3.8")]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(compute_next_version("0.3.7", [message]), expected)

    def test_prefix_and_metadata_dropped(self) -> None:
        self.assertEqual(compute_next_version(" v1.0.0-rc.1+b.5 ", ["fix: a"]), "1.0.1")

    def test_invalid_input(self) -> None:
        for bad in ("", "1.2", "01.2.3", "1.2.3.4", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute_next_version(bad, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", "feat: a")
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", [1])  # type: ignore[list-item]


class TestRenderAndBuild(unittest.TestCase):
    def test_grouped_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix(cli): crash",
            "feat: search",
            "Merge branch 'x'",
            "refactor(api)!: rename\n\nBREAKING CHANGE: use new name",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- **api:** rename\n  - use new name\n\n"
            "### Features\n\n- search\n\n"
            "### Fixes\n\n- **cli:** crash\n\n"
            "### Other Changes\n\n- tidy\n- Merge branch 'x'\n"
        )
        release = build_release("1.2.3", (message for message in commits))
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.notes, expected)
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_empty(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_blank_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", [])


if __name__ == "__main__":
    unittest.main()
