import unittest

from repo_ready.changelog_builder_d26o7b_044 import (
    Changelog,
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)

MESSAGES = [
    "docs: update README",
    "fix(lock): handle empty lockfile",
    "Merge branch 'topic'",
    "feat(cli): add --json flag",
    "refactor(api)!: drop legacy endpoint",
    "feat: support workspaces",
    "fix: tighten parsing\n\nBody.\n\nBREAKING CHANGE: blank names\nare rejected\nRefs: #12",
]


class TestParseCommit(unittest.TestCase):
    def test_type_and_subject(self) -> None:
        self.assertEqual(parse_commit("feat: add thing"), Commit("feat", "add thing"))

    def test_scoped_commits(self) -> None:
        self.assertEqual(parse_commit("fix(core/io): x"), Commit("fix", "x", "core/io"))
        self.assertEqual(parse_commit(" FEAT( ui ):  x \n"), Commit("feat", "x", "ui"))
        self.assertEqual(parse_commit("fix(): x"), Commit("fix", "x"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(parse_commit("feat!: x"), Commit("feat", "x", breaking=True))
        self.assertEqual(parse_commit("feat(a)!: x"), Commit("feat", "x", "a", breaking=True))

    def test_breaking_footers(self) -> None:
        for footer in ("BREAKING CHANGE: gone", "BREAKING-CHANGE: gone", "BREAKING CHANGE #gone"):
            for newline in ("\n", "\r\n"):
                with self.subTest(footer=footer, newline=newline):
                    message = newline.join(["fix(a): x", "", "Body.", "", footer])
                    self.assertEqual(
                        parse_commit(message), Commit("fix", "x", "a", True, ("gone",))
                    )

    def test_breaking_footer_continuation_ends_at_footer_or_blank_line(self) -> None:
        message = (
            "feat: x\n\nBREAKING CHANGE: one\n  two\nReviewed-by: Z\nignored\n"
            "BREAKING CHANGE: three\n\nignored"
        )
        self.assertEqual(parse_commit(message).breaking_notes, ("one two", "three"))

    def test_breaking_footer_without_description(self) -> None:
        self.assertEqual(
            parse_commit("fix: x\n\nBREAKING CHANGE:\nRefs: #1"), Commit("fix", "x", breaking=True)
        )

    def test_breaking_text_that_is_not_a_footer(self) -> None:
        for body in (
            "breaking change: lower case",
            "This is no BREAKING CHANGE: really",
            "BREAKING CHANGES: plural",
            "BREAKING CHANGE without separator",
        ):
            with self.subTest(body=body):
                self.assertEqual(parse_commit(f"fix: x\n\n{body}"), Commit("fix", "x"))

    def test_non_conventional_commits(self) -> None:
        for header in ("Merge branch 'a'", "feat add", "feat:", "feat:x", "(a): x", "feat(a(b)): x"):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(f"{header}\n\nBody"), Commit(None, header))

    def test_non_conventional_commit_with_breaking_footer(self) -> None:
        self.assertEqual(
            parse_commit("Drop API\n\nBREAKING CHANGE: gone"),
            Commit(None, "Drop API", None, True, ("gone",)),
        )

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order_and_skips_blank(self) -> None:
        self.assertEqual(
            parse_commits(["fix: b", "", " \n", "oops", "feat: a"]),
            [Commit("fix", "b"), Commit(None, "oops"), Commit("feat", "a")],
        )
        with self.assertRaises(TypeError):
            parse_commits([None])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def assert_bumps(self, base: str, cases: dict[str, str]) -> None:
        for message, expected in cases.items():
            with self.subTest(base=base, message=message):
                commits = parse_commits(["chore: first", message])
                self.assertEqual(next_version(base, commits), expected)

    def test_stable_bumps(self) -> None:
        self.assert_bumps(
            "1.4.2",
            {
                "fix!: x": "2.0.0",
                "fix: x\n\nBREAKING CHANGE: y": "2.0.0",
                "feat: x": "1.5.0",
                "fix: x": "1.4.3",
                "docs: x": "1.4.3",
                "not conventional": "1.4.3",
            },
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assert_bumps(
            "0.4.2",
            {
                "feat!: x": "0.5.0",
                "fix: x\n\nBREAKING CHANGE: y": "0.5.0",
                "feat: x": "0.5.0",
                "fix: x": "0.4.3",
                "not conventional": "0.4.3",
            },
        )
        self.assert_bumps("0.0.3", {"fix!: x": "0.1.0", "feat: x": "0.1.0", "fix: x": "0.0.4"})

    def test_highest_bump_wins_in_any_order(self) -> None:
        commits = parse_commits(MESSAGES)
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")
        self.assertEqual(next_version("1.4.2", reversed(commits)), "2.0.0")

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_prefix_and_metadata_are_dropped(self) -> None:
        self.assertEqual(next_version("v1.0.0-rc.1+build.5", [Commit("feat", "x")]), "1.1.0")

    def test_invalid_input(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "1.2.3-", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: x"])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_order(self) -> None:
        expected = (
            "## [2.0.0] - 2026-12-17\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop legacy endpoint\n"
            "- tighten parsing\n"
            "  - blank names are rejected\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json flag\n"
            "- support workspaces\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **lock:** handle empty lockfile\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update README\n"
            "- Merge branch 'topic'\n"
        )
        for _ in range(2):
            self.assertEqual(
                build_changelog("1.4.2", MESSAGES, "2026-12-17"), Changelog("2.0.0", expected)
            )

    def test_empty_groups_and_date_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", [Commit("fix", "a")]), "## [1.0.1]\n\n### Fixes\n\n- a\n"
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## [1.0.0]\n\n_No notable changes._\n"
        )

    def test_invalid_input(self) -> None:
        for bad in ("", "2026-02-30", "20260102", "2026-01-02\n", 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes("1.0.0", [], bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes(" ", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["feat: x"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
